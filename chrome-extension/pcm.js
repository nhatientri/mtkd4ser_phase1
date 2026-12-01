class PCMWindowProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Int16Array(4 * sampleRate);
    this.position = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      let sum = 0;
      for (const channel of channels) sum += channel[i];
      const mono = Math.max(-1, Math.min(1, sum / channels.length));
      this.samples[this.position++] = mono * (mono < 0 ? 32768 : 32767);
      if (this.position === this.samples.length) {
        this.port.postMessage(this.samples.buffer, [this.samples.buffer]);
        this.samples = new Int16Array(4 * sampleRate);
        this.position = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-window", PCMWindowProcessor);
