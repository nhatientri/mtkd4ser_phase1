// Session history: one entry per analysed window, kept in memory only (never audio).
// Times are seconds since the session started, not video time.

import {LABELS, argmax} from "./smoothing.js";

export class Timeline {
  constructor(labels = LABELS) {
    this.labels = labels;
    this.entries = [];
  }

  // entry: {start, end, state: "emotion" | "uncertain" | "no-speech" | "skipped" (model still busy),
  //         label (smoothed, or null), raw (per-window probs, or null), smoothed (probs, or null)}
  // Entries are kept in window order (by end time). A window skipped while the model was busy is
  // recorded before the in-flight result for the EARLIER window arrives, so arrival order is not
  // window order; appending would put the result after the skip, and toSRT would then drop it.
  add(entry) {
    insertByEnd(this.entries, entry);
    return entry;
  }

  // Share of analysed speech windows per emotion, by each window's raw top class.
  summary() {
    const counts = Object.fromEntries(this.labels.map(l => [l, 0]));
    let speech = 0;
    for (const e of this.entries) {
      if (!e.raw) continue;
      counts[this.labels[argmax(e.raw)]] += 1;
      speech += 1;
    }
    return {
      windows: this.entries.length,
      speechWindows: speech,
      skippedWindows: this.entries.filter(e => e.state === "skipped").length,
      share: Object.fromEntries(this.labels.map(l => [l, speech ? counts[l] / speech : 0])),
    };
  }

  toCSV() {
    const head = ["start_s", "end_s", "state", "label",
      ...this.labels.map(l => `raw_${l}`), ...this.labels.map(l => `smoothed_${l}`)];
    const fmt = values => this.labels.map((_, i) => values ? values[i].toFixed(4) : "");
    const rows = this.entries.map(e => [e.start.toFixed(2), e.end.toFixed(2), e.state, e.label ?? "",
      ...fmt(e.raw), ...fmt(e.smoothed)].join(","));
    return [head.join(","), ...rows].join("\n") + "\n";
  }

  // SubRip cues from the smoothed display. Windows overlap, so each cue covers only the audio a
  // window added after the previous one. Consecutive windows with the same text merge into one cue,
  // and windows without speech produce no cue.
  toSRT() {
    const cues = [];
    let previousEnd = 0;
    for (const e of this.entries) {
      const start = Math.max(e.start, previousEnd);
      if (e.end <= start) continue;  // defensive: never emit an empty or negative cue
      previousEnd = e.end;
      const text = e.state === "emotion" ? capitalize(e.label) : e.state === "uncertain" ? "Uncertain" : null;
      const last = cues[cues.length - 1];
      if (!text) continue;
      if (last && last.text === text && Math.abs(last.end - start) < 1e-6) last.end = e.end;
      else cues.push({start, end: e.end, text});
    }
    return cues.map((c, i) => `${i + 1}\n${srtTime(c.start)} --> ${srtTime(c.end)}\n${c.text}\n`).join("\n");
  }
}

// Insert into an array sorted by `end`, after any entries with the same end (stable).
export function insertByEnd(entries, entry) {
  let i = entries.length;
  while (i > 0 && entries[i - 1].end > entry.end) i--;
  entries.splice(i, 0, entry);
  return i;
}

export function capitalize(word) {
  return word ? word[0].toUpperCase() + word.slice(1) : word;
}

// Same format as mtkd4ser.inference._srt_time.
export function srtTime(t) {
  let ms = Math.round(t * 1000);
  const h = Math.floor(ms / 3_600_000); ms -= h * 3_600_000;
  const m = Math.floor(ms / 60_000); ms -= m * 60_000;
  const s = Math.floor(ms / 1000); ms -= s * 1000;
  const pad = (v, n = 2) => String(v).padStart(n, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms, 3)}`;
}
