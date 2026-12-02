// Turns per-window model outputs into a steady, honest display:
// temperature-scaled softmax → EMA over probabilities → hysteresis on the label → abstain.
// The abstain threshold is fitted on single calibrated windows (export_extension_model.py), so it
// is tested on the newest window's own probabilities, not on the EMA: averaging disagreeing
// windows lowers the top probability, which would push coverage far below the fitted target.

export const LABELS = ["anger", "happiness", "neutral", "sadness"];  // mtkd4ser/constants.py order

export function softmax(logits, temperature = 1) {
  const scaled = logits.map(v => v / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map(v => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

export class Smoother {
  // alpha: weight of the newest window in the EMA.
  // hold: windows a new class must lead before the displayed label switches.
  // threshold: below this top probability of the newest window the display says "Uncertain" (0 = never).
  // resetAfter: consecutive no-speech windows after which the history is forgotten.
  constructor({alpha = 0.4, hold = 2, threshold = 0, resetAfter = 2, labels = LABELS} = {}) {
    Object.assign(this, {alpha, hold, threshold, resetAfter, labels});
    this.reset();
  }

  reset() {
    this.ema = null;
    this.shown = null;
    this.pending = null;
    this.pendingCount = 0;
    this.silentRun = 0;
  }

  // probs: calibrated per-window probabilities, or null for a window without speech.
  update(probs) {
    if (!probs) {
      this.silentRun += 1;
      if (this.silentRun >= this.resetAfter) this.reset();
      return {state: "no-speech", label: null, probs: this.ema};
    }
    this.silentRun = 0;
    this.ema = this.ema
      ? this.ema.map((v, i) => (1 - this.alpha) * v + this.alpha * probs[i])
      : [...probs];

    const leader = argmax(this.ema);
    if (this.shown === null) {
      this.shown = leader;
      this.pending = null;
      this.pendingCount = 0;
    } else if (leader !== this.shown) {
      this.pendingCount = leader === this.pending ? this.pendingCount + 1 : 1;
      this.pending = leader;
      if (this.pendingCount >= this.hold) {
        this.shown = leader;
        this.pending = null;
        this.pendingCount = 0;
      }
    } else {
      this.pending = null;
      this.pendingCount = 0;
    }

    const confidence = this.ema[this.shown];
    // Also "Uncertain" while a switch is pending: the held label is no longer the EMA's leader.
    const uncertain = Math.max(...probs) < this.threshold || leader !== this.shown;
    return {
      state: uncertain ? "uncertain" : "emotion",
      label: uncertain ? null : this.labels[this.shown],
      confidence,
      probs: this.ema,
    };
  }
}
