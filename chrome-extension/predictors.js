// Inference backends behind one interface:
//   await predictor.load()          → {labels, temperature, threshold, calibrated, model}
//   await predictor.predict(x16k)   → array of 4 scores whose softmax is the class probabilities
//                                     (logits or log-probabilities; temperature applies to either)
// The ONNX (in-browser) backend is added in a later phase, behind the same interface.

import {MODEL_RATE, toInt16} from "./resample.js";

export const SERVER_URL = "http://127.0.0.1:8765";

export class BusyError extends Error {}

export class ServerPredictor {
  constructor(url = SERVER_URL, fetchImpl = (...args) => fetch(...args)) {
    this.url = url;
    this.fetch = fetchImpl;
  }

  async load() {
    let response;
    try {
      response = await this.fetch(this.url + "/health", {signal: AbortSignal.timeout(2000)});
    } catch {
      throw new Error("Start the local model server, then try again.");
    }
    if (!response.ok) throw new Error("The local model server did not answer correctly.");
    const health = await response.json();
    return {
      labels: health.labels,
      temperature: health.temperature ?? 1,
      threshold: health.threshold ?? 0,
      calibrated: Boolean(health.calibrated),
      model: health.model ?? {},
      backend: "Local server",
    };
  }

  async predict(samples16k, signal) {
    let response;
    try {
      response = await this.fetch(this.url + "/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-MTKD4SER-Extension": "1",
          "X-Sample-Rate": String(MODEL_RATE),
        },
        body: toInt16(samples16k).buffer,
        signal,
      });
    } catch (error) {
      if (error instanceof TypeError) throw new Error("Local server disconnected. Restart it to resume.");
      throw error;
    }
    const result = await response.json();
    if (response.status === 503) throw new BusyError(result.error);
    if (!response.ok) throw new Error(result.error || "The local model could not analyze this window.");
    // The server's own energy check can still reject a window the extension's gate passed.
    return result.log_probs ?? null;
  }
}

// In-browser inference with onnxruntime-web (vendored by `npm run vendor`) on the model written by
// `python export_extension_model.py --onnx --int8`. No network access at all.
// provider: "wasm" (default) or "webgpu". In Chrome 158 the WebGPU backend fails at run time on
// this graph (ScatterND with a zero-sized tensor), so it is opt-in for experiments only.
// threads: WASM threads (0 = up to 4 if the page is cross-origin isolated, else 1). The extension is
// NOT isolated on purpose: with COOP/COEP in the manifest, tab capture fails in the offscreen document
// ("Error starting tab capture"), so inference is single-threaded: ~1.2 s per 6 s window on an M1,
// under the 2 s hop (CHANGE17).
// model: "auto" = fp32 model.onnx: exact, and as fast as int8 single-threaded (1223 vs 1193 ms median,
// p95 1244 vs 1445 ms), so int8 (half the size) is only used when named.
export class OnnxPredictor {
  constructor({base = globalThis.chrome?.runtime?.getURL?.("") ?? "./", provider = "wasm", threads = 0,
    model = "auto"} = {}) {
    Object.assign(this, {base, provider, threads, model});
  }

  async load() {
    let meta;
    try {
      meta = await (await fetch(this.base + "model/model_meta.json")).json();
    } catch {
      throw new Error("No in-browser model. Run: python export_extension_model.py --onnx --int8");
    }
    const ort = await import(this.base + "vendor/ort.all.min.mjs").catch(() => {
      throw new Error("onnxruntime-web is missing. In chrome-extension/, run: npm install --no-save "
        + "onnxruntime-web@1.31.1 && npm run vendor");
    });
    ort.env.wasm.wasmPaths = this.base + "vendor/";
    const isolated = globalThis.crossOriginIsolated === true;
    ort.env.wasm.numThreads = this.threads || (isolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1);

    const file = this.model !== "auto" ? this.model : (meta.onnx?.file ?? "model.onnx");
    if (this.model === "model.int8.onnx" && !(meta.int8?.top1_agreement >= 0.98)) {
      throw new Error("The int8 model did not pass its parity check. Use the fp32 model.");
    }
    const started = performance.now();
    this.session = await ort.InferenceSession.create(this.base + "model/" + file,
      {executionProviders: [this.provider]});
    this.ort = ort;
    this.loadMs = performance.now() - started;
    const used = this.provider;
    return {
      labels: meta.labels,
      temperature: meta.temperature ?? 1,
      threshold: meta.threshold ?? 0,
      calibrated: Boolean(meta.calibrated),
      model: {checkpoint: meta.checkpoint, backbone: meta.backbone, file},
      backend: `In browser · ${used === "wasm" ? `WASM ×${ort.env.wasm.numThreads}` : used}`,
    };
  }

  async predict(samples16k) {
    const input = new this.ort.Tensor("float32", Float32Array.from(samples16k), [1, samples16k.length]);
    const output = await this.session.run({input_values: input});
    return Array.from(output.logits.data);
  }
}

export const BACKENDS = {browser: "In this browser", server: "Local Python server"};
export const DEFAULT_BACKEND = "browser";
