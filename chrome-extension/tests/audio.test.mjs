import test from "node:test";
import assert from "node:assert/strict";
import {resample, toInt16, MODEL_RATE} from "../resample.js";
import {speechGate} from "../vad.js";

function tone(seconds, rate, freq, amp = 0.4, modulate = false) {
  const x = new Float32Array(Math.round(seconds * rate));
  for (let i = 0; i < x.length; i++) {
    const t = i / rate;
    x[i] = amp * Math.sin(2 * Math.PI * freq * t) * (modulate ? 1 + 0.5 * Math.sin(2 * Math.PI * 3 * t) : 1);
  }
  return x;
}

function dominantFrequency(x, rate) {
  // Zero-crossing estimate, away from the edges.
  let crossings = 0;
  const a = Math.floor(x.length * 0.1), b = Math.floor(x.length * 0.9);
  for (let i = a + 1; i < b; i++) if ((x[i - 1] < 0) !== (x[i] < 0)) crossings++;
  return crossings / 2 / ((b - a) / rate);
}

test("resample keeps a tone's frequency and length", () => {
  for (const rate of [44_100, 48_000]) {
    const y = resample(tone(1, rate, 440), rate);
    assert.equal(y.length, MODEL_RATE);
    assert.ok(Math.abs(dominantFrequency(y, MODEL_RATE) - 440) < 3);
  }
});

test("resample removes content above the new Nyquist frequency", () => {
  const y = resample(tone(1, 48_000, 12_000), 48_000);
  const rms = Math.sqrt(y.slice(1000, -1000).reduce((s, v) => s + v * v, 0) / (y.length - 2000));
  assert.ok(rms < 0.01, `aliased rms ${rms}`);
});

test("toInt16 clips and scales", () => {
  assert.deepEqual([...toInt16(Float32Array.from([0, 1, -1, 2]))], [0, 32767, -32768, 32767]);
});

test("speech gate: silence and a short click fail, modulated tone passes", () => {
  assert.equal(speechGate(new Float32Array(4 * MODEL_RATE), MODEL_RATE).speech, false);
  const click = new Float32Array(4 * MODEL_RATE);
  click.set(tone(0.1, MODEL_RATE, 300, 0.5), MODEL_RATE);
  assert.equal(speechGate(click, MODEL_RATE).speech, false);
  const speechy = speechGate(tone(4, MODEL_RATE, 220, 0.4, true), MODEL_RATE);
  assert.equal(speechy.speech, true);
  assert.ok(speechy.speechS > 3);
});

test("speech gate needs at least a second of activity", () => {
  const x = new Float32Array(4 * MODEL_RATE);
  x.set(tone(0.6, MODEL_RATE, 220, 0.4, true), MODEL_RATE);
  const gate = speechGate(x, MODEL_RATE);
  assert.equal(gate.speech, false);
  assert.equal(gate.reason, "too little speech");
});

test("speech gate bridges short gaps without counting them as speech", () => {
  const x = new Float32Array(6 * MODEL_RATE);
  for (const time of [1, 1.3, 1.6, 1.9, 2.2]) x[Math.round(time * MODEL_RATE) + 200] = 1;
  assert.equal(speechGate(x, MODEL_RATE).speech, false);

  x.fill(0);
  x.set(tone(0.6, MODEL_RATE, 220), 0.99 * MODEL_RATE);
  x.set(tone(0.6, MODEL_RATE, 220), 1.8 * MODEL_RATE);
  const gate = speechGate(x, MODEL_RATE, {minSpeechS: 0.9});
  assert.equal(gate.speech, true);
  assert.ok(Math.abs(gate.speechS - 1.2) < 0.01);
  assert.equal(gate.start / MODEL_RATE, 0.74);
  assert.equal(gate.end / MODEL_RATE, 2.65);
});

test("speech gate returns padded bounds around the speech, so silence is trimmed", () => {
  const x = new Float32Array(6 * MODEL_RATE);
  x.set(tone(2, MODEL_RATE, 220, 0.4, true), 3 * MODEL_RATE);  // speech from 3 s to 5 s
  const gate = speechGate(x, MODEL_RATE);
  assert.equal(gate.speech, true);
  assert.ok(Math.abs(gate.start / MODEL_RATE - 2.75) < 0.1, `start ${gate.start / MODEL_RATE}`);
  assert.ok(Math.abs(gate.end / MODEL_RATE - 5.25) < 0.1, `end ${gate.end / MODEL_RATE}`);
});
