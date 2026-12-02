// Band-limited resampling (windowed sinc) from the tab's sample rate to the model's 16 kHz.
// The AudioContext stays at the native rate so tab playback keeps its quality.

export const MODEL_RATE = 16_000;
const ZERO_CROSSINGS = 16;

function blackman(x) {
  // x in [-1, 1]
  return 0.42 + 0.5 * Math.cos(Math.PI * x) + 0.08 * Math.cos(2 * Math.PI * x);
}

const OVERSAMPLE = 256;  // kernel table entries per input sample
const kernels = new Map();

// Windowed-sinc kernel sampled every 1/OVERSAMPLE input samples, cached per rate pair, so the
// inner loop is a table lookup instead of three trig calls per tap.
function kernelTable(cutoff) {
  if (kernels.has(cutoff)) return kernels.get(cutoff);
  const halfWidth = ZERO_CROSSINGS / cutoff;
  const size = Math.ceil(halfWidth * OVERSAMPLE) + 2;
  const table = new Float32Array(size);
  for (let k = 0; k < size; k++) {
    const t = k / OVERSAMPLE;
    const x = cutoff * t;
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    table[k] = t <= halfWidth ? cutoff * sinc * blackman(t / halfWidth) : 0;
  }
  const entry = {table, halfWidth};
  kernels.set(cutoff, entry);
  return entry;
}

export function resample(input, fromRate, toRate = MODEL_RATE) {
  if (fromRate === toRate) return Float32Array.from(input);
  const ratio = toRate / fromRate;
  // Low-pass just below the lower Nyquist frequency, relative to the input rate.
  const cutoff = 0.95 * Math.min(1, ratio);
  const {table, halfWidth} = kernelTable(cutoff);
  const length = Math.floor(input.length * ratio);
  const output = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const center = i / ratio;
    const first = Math.max(0, Math.ceil(center - halfWidth));
    const last = Math.min(input.length - 1, Math.floor(center + halfWidth));
    let sum = 0;
    let norm = 0;
    for (let j = first; j <= last; j++) {
      const pos = Math.abs(j - center) * OVERSAMPLE;
      const k = pos | 0;
      const w = table[k] + (table[k + 1] - table[k]) * (pos - k);
      sum += input[j] * w;
      norm += w;
    }
    // Normalising by the tap sum keeps DC gain at 1, including at the edges.
    output[i] = norm ? sum / norm : 0;
  }
  return output;
}

export function toInt16(samples) {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    out[i] = v * (v < 0 ? 32768 : 32767);
  }
  return out;
}
