/*
 * AudioWorklet processors for the clinic voice agent (no build step, ES2020).
 *
 * pcm-capture: microphone -> mono Int16 "linear16" at 16 kHz.
 *   The AudioContext is often forced to 44.1/48 kHz by the OS (common on
 *   Windows), so the processor reads the real AudioWorkletGlobalScope
 *   `sampleRate` and resamples to 16000 Hz before batching 1600 samples
 *   (100 ms) per transferable ArrayBuffer. RMS is reported per batch.
 *
 * pcm-player: 24 kHz Float32 ring buffer (30 s) with fractional resampling
 *   to the playback context's real rate. Posts {type:"drained"} when the
 *   buffer empties after having audio.
 */

const CAPTURE_RATE = 16000;
const CAPTURE_BATCH = 1600; // 100 ms at 16 kHz
const PLAYER_SOURCE_RATE = 24000;
const PLAYER_CAPACITY_S = 30;

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / CAPTURE_RATE;
    this.frame = new Int16Array(CAPTURE_BATCH);
    this.filled = 0;
    this.sumSquares = 0;
    this.rawSamples = 0;
    this.lastSample = 0;
    this.position = 1;
  }

  flush() {
    const chunk = new Int16Array(this.frame);
    const rms =
      this.rawSamples > 0 ? Math.sqrt(this.sumSquares / this.rawSamples) : 0;
    this.port.postMessage(chunk.buffer, [chunk.buffer]);
    this.port.postMessage({ rms });
    this.filled = 0;
    this.sumSquares = 0;
    this.rawSamples = 0;
  }

  emit(value) {
    const clamped = value > 1 ? 1 : value < -1 ? -1 : value;
    this.frame[this.filled] = Math.round(
      clamped < 0 ? clamped * 32768 : clamped * 32767
    );
    this.filled += 1;
    if (this.filled === CAPTURE_BATCH) {
      this.flush();
    }
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel || channel.length === 0) {
      return true;
    }

    for (let i = 0; i < channel.length; i += 1) {
      const value = channel[i];
      this.sumSquares += value * value;
    }
    this.rawSamples += channel.length;

    // Virtual array: index 0 is the previous block's last sample, index k is
    // channel[k - 1]. Linear interpolation advances by `ratio` per output.
    const virtualLength = channel.length + 1;
    let position = this.position;
    while (position <= virtualLength - 2) {
      const index = Math.floor(position);
      const left = index === 0 ? this.lastSample : channel[index - 1];
      const right = channel[index];
      const fraction = position - index;
      this.emit(left + (right - left) * fraction);
      position += this.ratio;
    }

    this.lastSample = channel[channel.length - 1];
    this.position = position - (virtualLength - 1);
    return true;
  }
}

class PcmPlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = PLAYER_SOURCE_RATE * PLAYER_CAPACITY_S;
    this.buffer = new Float32Array(this.capacity);
    this.readIndex = 0;
    this.writeIndex = 0;
    this.available = 0;
    this.fraction = 0;
    this.step = PLAYER_SOURCE_RATE / sampleRate;
    this.hadAudio = false;
    this.port.onmessage = (event) => this.handleMessage(event.data);
  }

  handleMessage(message) {
    if (!message) {
      return;
    }

    if (message.type === "push") {
      const incoming =
        message.samples instanceof Float32Array
          ? message.samples
          : new Float32Array(message.samples);
      if (incoming.length === 0) {
        return;
      }
      if (incoming.length >= this.capacity) {
        this.buffer.set(incoming.subarray(incoming.length - this.capacity));
        this.readIndex = 0;
        this.writeIndex = 0;
        this.available = this.capacity;
        this.fraction = 0;
        this.hadAudio = true;
        return;
      }
      const overflow = this.available + incoming.length - this.capacity;
      if (overflow > 0) {
        this.readIndex = (this.readIndex + overflow) % this.capacity;
        this.available -= overflow;
        this.fraction = 0;
      }
      for (let i = 0; i < incoming.length; i += 1) {
        this.buffer[this.writeIndex] = incoming[i];
        this.writeIndex = (this.writeIndex + 1) % this.capacity;
      }
      this.available += incoming.length;
      this.hadAudio = true;
      return;
    }

    if (message.type === "clear") {
      this.readIndex = 0;
      this.writeIndex = 0;
      this.available = 0;
      this.fraction = 0;
      this.hadAudio = false;
    }
  }

  process(_inputs, outputs) {
    const output = outputs[0] && outputs[0][0];
    if (!output) {
      return true;
    }

    for (let i = 0; i < output.length; i += 1) {
      if (this.available <= 0) {
        output[i] = 0;
        continue;
      }
      const first = this.buffer[this.readIndex];
      const second =
        this.available > 1
          ? this.buffer[(this.readIndex + 1) % this.capacity]
          : first;
      output[i] = first + (second - first) * this.fraction;

      this.fraction += this.step;
      while (this.fraction >= 1 && this.available > 0) {
        this.fraction -= 1;
        this.readIndex = (this.readIndex + 1) % this.capacity;
        this.available -= 1;
        if (this.available === 0) {
          this.fraction = 0;
        }
      }
    }

    if (this.available === 0 && this.hadAudio) {
      this.hadAudio = false;
      this.port.postMessage({ type: "drained" });
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCaptureProcessor);
registerProcessor("pcm-player", PcmPlayerProcessor);
