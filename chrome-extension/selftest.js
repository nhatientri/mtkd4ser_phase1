// Developer page: chrome-extension://<id>/selftest.html. Checks parity with PyTorch on the
// fixtures and times one 6 s window per backend. Results also go to window.selftest (automation).
import {OnnxPredictor} from "./predictors.js";
import {softmax, argmax} from "./smoothing.js";

const out = document.querySelector("#out");
const log = line => { out.textContent = (out.textContent === "running…" ? "" : out.textContent) + line + "\n"; };

function decode(b64) {
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}

async function trial(config, fixtures) {
  const predictor = new OnnxPredictor(config);
  const info = await predictor.load();
  let maxDiff = 0, agree = 0;
  for (const clip of fixtures.clips) {
    const p = softmax(await predictor.predict(decode(clip.audio_f32_b64)));
    maxDiff = Math.max(maxDiff, ...p.map((v, i) => Math.abs(v - clip.probs[i])));
    agree += argmax(p) === argmax(clip.probs);
  }
  const x = new Float32Array(96_000).map(() => (Math.random() - 0.5) * 0.2);
  await predictor.predict(x);
  const times = [];
  for (let i = 0; i < 10; i++) {
    const t = performance.now();
    await predictor.predict(x);
    times.push(performance.now() - t);
  }
  times.sort((a, b) => a - b);
  return {config, backend: info.backend, file: info.model.file, loadMs: Math.round(predictor.loadMs),
    medianMs: Math.round(times[5]), p95Ms: Math.round(times[9]), maxDiff, agree, n: fixtures.clips.length};
}

const fixtures = await (await fetch("model/fixtures.json")).json();
log(`crossOriginIsolated: ${crossOriginIsolated} · cores: ${navigator.hardwareConcurrency} · WebGPU: ${Boolean(navigator.gpu)}`);
// One configuration per page load: onnxruntime-web initialises WASM (thread count included) once
// per page. e.g. selftest.html?provider=wasm&threads=4&model=model.int8.onnx
const params = new URLSearchParams(location.search);
const configs = [{
  provider: params.get("provider") ?? "wasm",
  threads: Number(params.get("threads") ?? 0),
  model: params.get("model") ?? "auto",
}];
const results = [];
for (const config of configs) {
  try {
    const r = await trial(config, fixtures);
    results.push(r);
    log(`${r.backend.padEnd(28)} ${r.file.padEnd(16)} load ${r.loadMs} ms · 6 s window median ${r.medianMs} ms, p95 ${r.p95Ms} ms · max|Δp| ${r.maxDiff.toExponential(1)} · top-1 ${r.agree}/${r.n}`);
  } catch (error) {
    results.push({config, error: String(error.message || error)});
    log(`${JSON.stringify(config)}: FAILED ${error.message || error}`);
  }
}
window.selftest = {done: true, crossOriginIsolated, results};
log("done");
