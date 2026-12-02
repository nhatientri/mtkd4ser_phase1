// AudioWorklet: mixes the tab audio to mono and posts the latest WINDOW_S seconds every HOP_S
// seconds, as Float32 at the context's native rate, with the sample index where the window ends.

const WINDOW_S = 6;  // 6 s trimmed to speech: dev UR 67.2 vs 64.7 at 4 s (CHANGE17)
const HOP_S = 2;

class PCMWindowProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.window = Math.round(WINDOW_S * sampleRate);
    this.hop = Math.round(HOP_S * sampleRate);
    this.ring = new Float32Array(this.window);
    this.write = 0;       // next write position in the ring
    this.total = 0;       // samples received since the start
    this.sinceHop = 0;
  }

  emit() {
    const out = new Float32Array(this.window);
    out.set(this.ring.subarray(this.write));
    out.set(this.ring.subarray(0, this.write), this.window - this.write);
    this.port.postMessage({samples: out, endFrame: this.total, rate: sampleRate}, [out.buffer]);
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      let sum = 0;
      for (const channel of channels) sum += channel[i];
      this.ring[this.write] = Math.max(-1, Math.min(1, sum / channels.length));
      this.write = (this.write + 1) % this.window;
      this.total += 1;
      this.sinceHop += 1;
      // The first window is sent once WINDOW_S seconds have arrived (sinceHop is then WINDOW_S),
      // then one every HOP_S.
      if (this.total >= this.window && this.sinceHop >= this.hop) {
        this.sinceHop = 0;
        this.emit();
      }
    }
    return true;
  }
}

registerProcessor("pcm-window", PCMWindowProcessor);
