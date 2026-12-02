import test from "node:test";
import assert from "node:assert/strict";
import {Smoother, softmax, argmax, LABELS} from "../smoothing.js";
import {Timeline, srtTime} from "../timeline.js";

const close = (a, b, eps = 1e-9) => a.every((v, i) => Math.abs(v - b[i]) < eps);
const ANGER = [0.7, 0.1, 0.1, 0.1];
const NEUTRAL = [0.1, 0.1, 0.7, 0.1];

test("softmax is shift-invariant and temperature flattens", () => {
  const p = softmax([2, 1, 0, -1]);
  assert.ok(close(p, softmax([12, 11, 10, 9])));
  assert.ok(close(softmax(p.map(Math.log)), p));   // log-probs round-trip
  assert.ok(softmax([2, 1, 0, -1], 2)[0] < p[0]);
  assert.equal(argmax(p), 0);
});

test("hysteresis: one odd window does not flip the label, and is shown as Uncertain", () => {
  const s = new Smoother({alpha: 1, hold: 2});
  assert.equal(s.update(ANGER).label, "anger");
  assert.equal(s.update(NEUTRAL).state, "uncertain"); // first window of a new leader: switch pending
  assert.equal(s.update(ANGER).label, "anger");
  assert.equal(s.update(NEUTRAL).state, "uncertain");
  assert.equal(s.update(NEUTRAL).label, "neutral");   // second consecutive window
});

test("never shows a held label as confident while another class leads", () => {
  const s = new Smoother({threshold: 0.5, hold: 2});
  s.update([0.03, 0.03, 0.9, 0.04]);
  const out = s.update([0.9, 0.03, 0.03, 0.04]);
  assert.ok(!(out.state === "emotion" && out.label === "neutral" && out.confidence < 0.5));
});

test("abstain uses the newest window, not the EMA, so a confident change is not hidden", () => {
  const s = new Smoother({alpha: 0.4, hold: 1, threshold: 0.58});
  s.update([0.2, 0.1, 0.6, 0.1]);
  const out = s.update([0.62, 0.1, 0.18, 0.1]);   // EMA top ≈ 0.43, window top 0.62
  assert.equal(out.state, "emotion");
});

test("EMA smooths probabilities", () => {
  const s = new Smoother({alpha: 0.5});
  s.update(ANGER);
  const out = s.update(NEUTRAL);
  assert.ok(close(out.probs, [0.4, 0.1, 0.4, 0.1]));
});

test("abstains below the threshold and resets after silence", () => {
  const s = new Smoother({alpha: 1, threshold: 0.5});
  const flat = s.update([0.3, 0.3, 0.2, 0.2]);
  assert.equal(flat.state, "uncertain");
  assert.equal(flat.label, null);
  assert.equal(s.update(null).state, "no-speech");
  assert.equal(s.update(null).state, "no-speech");
  assert.equal(s.ema, null);
  assert.equal(s.update(NEUTRAL).label, "neutral");   // fresh start shows the new leader at once
});

test("timeline summary, CSV and SRT", () => {
  const t = new Timeline();
  t.add({start: 0, end: 4, state: "emotion", label: "anger", raw: ANGER, smoothed: ANGER});
  t.add({start: 2, end: 6, state: "emotion", label: "anger", raw: NEUTRAL, smoothed: ANGER});
  t.add({start: 4, end: 8, state: "no-speech", label: null, raw: null, smoothed: null});
  t.add({start: 6, end: 10, state: "uncertain", label: null, raw: NEUTRAL, smoothed: NEUTRAL});
  t.add({start: 4, end: 8, state: "emotion", label: "anger", raw: ANGER, smoothed: ANGER}); // stale, out of order
  t.add({start: 10, end: 14, state: "skipped", label: null, raw: null, smoothed: null});
  const summary = t.summary();
  assert.equal(summary.speechWindows, 4);
  assert.equal(summary.skippedWindows, 1);
  assert.ok(Math.abs(summary.share.neutral - 2 / 4) < 1e-9);

  const csv = t.toCSV().trim().split("\n");
  assert.equal(csv.length, 7);
  assert.ok(csv[6].startsWith("10.00,14.00,skipped,,"));
  assert.equal(csv[0].split(",").length, 4 + 2 * LABELS.length);
  assert.ok(csv[3].startsWith("4.00,8.00,no-speech,,"));

  assert.equal(t.toSRT(), [
    "1\n00:00:00,000 --> 00:00:06,000\nAnger\n",
    "2\n00:00:08,000 --> 00:00:10,000\nUncertain\n",
  ].join("\n"));
});

test("a result that arrives after a later skipped window keeps its place and its subtitle", () => {
  const t = new Timeline();
  t.add({start: 2, end: 8, state: "skipped", label: null, raw: null, smoothed: null});      // arrives first
  t.add({start: 0, end: 6, state: "emotion", label: "anger", raw: ANGER, smoothed: ANGER});  // in-flight result
  assert.deepEqual(t.entries.map(e => e.end), [6, 8]);
  const csv = t.toCSV().trim().split("\n");
  assert.ok(csv[1].startsWith("0.00,6.00,emotion,anger"));
  assert.equal(t.toSRT(), "1\n00:00:00,000 --> 00:00:06,000\nAnger\n");
});

test("srtTime matches inference._srt_time", () => {
  assert.equal(srtTime(0), "00:00:00,000");
  assert.equal(srtTime(3723.4567), "01:02:03,457");
});
