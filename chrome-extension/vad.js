// Energy-based speech gate, ported from mtkd4ser.inference.speech_segments (same frame size and
// thresholds), plus a minimum amount of speech per window. It also returns the span from the
// first to the last speech run (padded), and the model only sees that span: on dev, feeding
// silence-padded 4 s windows instead cost about 10 pp UR (CHANGE17). It only removes silence, quiet
// background and clicks: steady music or noise at speech level still passes, so the UI must not
// present a passed window as "speech detected" with certainty.

export const VAD_DEFAULTS = {
  frameS: 0.03,
  minSpeechS: 0.25,     // loud cores shorter than this are clicks
  minSilenceS: 0.4,     // shorter gaps are bridged
  floorDb: 12,
  peakDb: 45,
  silenceDbfs: -60,
  padS: 0.25,           // word onsets and endings are quieter than their peak
  minWindowSpeechS: 1.0, // a window needs this much active speech to be sent to the model
};

function percentile(values, p) {
  const sorted = Float64Array.from(values).sort();
  const pos = (sorted.length - 1) * p;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function speechGate(samples, rate, options = {}) {
  const o = {...VAD_DEFAULTS, ...options};
  const hop = Math.max(Math.floor(o.frameS * rate), 1);
  const frameSeconds = hop / rate;
  const n = Math.floor(samples.length / hop);
  const none = reason => ({speech: false, speechS: 0, start: 0, end: 0, reason});
  if (n === 0) return none("silence");

  const db = new Float64Array(n);
  let max = -Infinity;
  for (let f = 0; f < n; f++) {
    let sum = 0;
    for (let i = f * hop; i < (f + 1) * hop; i++) sum += samples[i] * samples[i];
    db[f] = 20 * Math.log10(Math.sqrt(sum / hop) + 1e-8);
    if (db[f] > max) max = db[f];
  }
  if (max < o.silenceDbfs) return none("silence");

  const threshold = Math.min(Math.max(percentile(db, 0.1) + o.floorDb, max - o.peakDb), max - 10);
  const runs = [];
  let runStart = -1;
  for (let f = 0; f <= n; f++) {
    const active = f < n && db[f] > threshold;
    if (active && runStart < 0) runStart = f;
    if (!active && runStart >= 0) {
      const last = runs[runs.length - 1];
      const activeFrames = f - runStart;
      if (last && (runStart - last.end) * frameSeconds < o.minSilenceS) {
        last.end = f;
        last.activeFrames += activeFrames;
      } else {
        runs.push({start: runStart, end: f, activeFrames});
      }
      runStart = -1;
    }
  }
  const kept = runs.filter(run => run.activeFrames * frameSeconds >= o.minSpeechS);
  const speechS = kept.reduce((sum, run) => sum + run.activeFrames, 0) * frameSeconds;
  if (speechS < o.minWindowSpeechS) return {...none("too little speech"), speechS};
  // Sample range from the first to the last kept run, padded on both sides.
  const pad = Math.round(o.padS * rate);
  const start = Math.max(0, kept[0].start * hop - pad);
  const end = Math.min(samples.length, kept[kept.length - 1].end * hop + pad);
  return {speech: true, speechS, start, end, reason: "speech"};
}
