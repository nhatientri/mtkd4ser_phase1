import test from "node:test";
import assert from "node:assert/strict";
import {ServerPredictor, BusyError} from "../predictors.js";

const reply = (status, body) => Promise.resolve({ok: status < 400, status, json: async () => body});

test("load reads calibration and model info from /health", async () => {
  const p = new ServerPredictor("http://x", async url => {
    assert.equal(url, "http://x/health");
    return reply(200, {ready: true, labels: ["a"], temperature: 1.5, threshold: 0.4, calibrated: true, model: {checkpoint: "m.pth"}});
  });
  assert.deepEqual(await p.load(), {labels: ["a"], temperature: 1.5, threshold: 0.4, calibrated: true,
    model: {checkpoint: "m.pth"}, backend: "Local server"});
});

test("load explains a missing server", async () => {
  const p = new ServerPredictor("http://x", async () => { throw new TypeError("fetch failed"); });
  await assert.rejects(p.load(), /Start the local model server/);
});

test("predict sends 16 kHz int16 with the client header and returns log-probs", async () => {
  let sent;
  const p = new ServerPredictor("http://x", async (url, init) => {
    sent = {url, init};
    return reply(200, {emotion: "neutral", probs: {}, log_probs: [-2, -2, -0.1, -3]});
  });
  const out = await p.predict(new Float32Array(16000).fill(0.5));
  assert.deepEqual(out, [-2, -2, -0.1, -3]);
  assert.equal(sent.url, "http://x/predict");
  assert.equal(sent.init.headers["X-Sample-Rate"], "16000");
  assert.equal(sent.init.headers["X-MTKD4SER-Extension"], "1");
  assert.equal(sent.init.body.byteLength, 32000);
});

test("predict maps busy, server-side no-speech and disconnects", async () => {
  await assert.rejects(new ServerPredictor("x", () => reply(503, {error: "busy"})).predict(new Float32Array(4)), BusyError);
  assert.equal(await new ServerPredictor("x", () => reply(200, {log_probs: null})).predict(new Float32Array(4)), null);
  await assert.rejects(new ServerPredictor("x", async () => { throw new TypeError("x"); }).predict(new Float32Array(4)),
    /disconnected/);
});
