/**
 * pedaLM Browser Live Real-Time DSP Engine (Web Audio AudioWorklet + Native C++ ConvolverNode).
 * Runs baked `NAM-Nano WaveNet (C=8, K=3, d=1..128)` + `Post-FIR 512` + `Stereo Reverb IR`
 * directly on the user's guitar/bass audio interface at 48 kHz with zero server round-trip latency.
 */

const WORKLET_CODE = `
class NAMNanoProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ready = false;
    this.bypass = false;
    this.gateThresh = 0.0; // linear RMS threshold (0 = off)
    this.gateEnv = 0.0;
    this.gateGain = 1.0;

    this.C = 8;
    this.BUF = 512;
    this.MASK = 511;
    this.pos = 0;

    this.inW = null;
    this.inB = null;
    this.headW = null;
    this.headB = 0;
    this.skip = 1;
    this.layers = [];
    this.rings = [];
    this.cur = new Float32Array(128 * 8);
    this.acc = new Float32Array(128 * 8);
    this.xGated = new Float32Array(128);
    this.zTmp = new Float32Array(8);

    this.port.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "load" && msg.weights) {
        this._loadWeights(msg.weights);
      } else if (msg.type === "param") {
        if (typeof msg.bypass === "boolean") this.bypass = msg.bypass;
        if (typeof msg.gateDb === "number") {
          this.gateThresh = msg.gateDb <= -79 ? 0.0 : Math.pow(10, msg.gateDb / 20);
        }
      } else if (msg.type === "reset") {
        this._resetState();
      }
    };
  }

  _loadWeights(w) {
    const C = w.ch || 8;
    this.C = C;
    this.inW = new Float32Array(w.in_w);
    this.inB = new Float32Array(w.in_b);
    this.headW = new Float32Array(w.head_w);
    this.headB = Number(w.head_b || 0);
    this.skip = Number(w.skip || 0);
    this.cur = new Float32Array(128 * C);
    this.acc = new Float32Array(128 * C);
    this.zTmp = new Float32Array(C);
    this.layers = (w.layers || []).map(ly => ({
      d: ly.d | 0,
      cw: new Float32Array(ly.cw),
      cb: new Float32Array(ly.cb),
      mw: new Float32Array(ly.mw),
      mb: new Float32Array(ly.mb),
    }));
    this.rings = this.layers.map(() => new Float32Array(this.BUF * C));
    this.pos = 0;
    this.ready = true;
    this.port.postMessage({ type: "loaded", layers: this.layers.length, ch: C });
  }

  _resetState() {
    for (let i = 0; i < this.rings.length; i++) this.rings[i].fill(0);
    this.pos = 0;
    this.gateEnv = 0;
    this.gateGain = 1;
  }

  process(inputs, outputs) {
    const inp = inputs[0];
    const out = outputs[0];
    if (!out || !out[0]) return true;
    const outL = out[0];
    const outR = out[1] || null;
    const n = outL.length;

    if (!inp || !inp[0] || !this.ready || this.bypass) {
      const src = (inp && inp[0]) ? inp[0] : null;
      for (let t = 0; t < n; t++) {
        const v = src ? src[t] : 0;
        outL[t] = v;
        if (outR) outR[t] = v;
      }
      return true;
    }

    const inCh = inp[0];
    const C = this.C;
    const MASK = this.MASK;
    const cur = this.cur;
    const acc = this.acc;
    const inW = this.inW;
    const inB = this.inB;
    const headW = this.headW;
    const headB = this.headB;
    const skip = this.skip;

    // 1. Optional gentle noise gate + input projection
    const gThresh = this.gateThresh;
    let gEnv = this.gateEnv;
    let gGain = this.gateGain;

    for (let t = 0; t < n; t++) {
      let x = inCh[t];
      if (gThresh > 0) {
        const ax = x < 0 ? -x : x;
        gEnv = ax > gEnv ? (0.04 * ax + 0.96 * gEnv) : (0.0008 * ax + 0.9992 * gEnv);
        const target = gEnv >= gThresh ? 1.0 : 0.0;
        gGain += (target - gGain) * (target > gGain ? 0.08 : 0.004);
        x *= gGain;
      }
      this.xGated[t] = x;
      const base = t * C;
      for (let c = 0; c < C; c++) {
        cur[base + c] = inW[c] * x + inB[c];
        acc[base + c] = 0.0;
      }
    }
    this.gateEnv = gEnv;
    this.gateGain = gGain;

    // 2. Layer-by-layer dilated causal Conv1d (K=3) + tanh + 1x1 mix + residual
    const zTmp = this.zTmp;
    for (let li = 0; li < this.layers.length; li++) {
      const ly = this.layers[li];
      const d = ly.d;
      const d2 = d << 1;
      const cw = ly.cw;
      const cb = ly.cb;
      const mw = ly.mw;
      const mb = ly.mb;
      const ring = this.rings[li];

      for (let t = 0; t < n; t++) {
        const idx0 = (this.pos + t) & MASK;
        const rBase0 = idx0 * C;
        const cBase = t * C;
        for (let c = 0; c < C; c++) ring[rBase0 + c] = cur[cBase + c];

        const rBase1 = ((idx0 - d) & MASK) * C;
        const rBase2 = ((idx0 - d2) & MASK) * C;

        // Conv1d(C -> C, K=3): cw layout is [co, ci, k] -> index = (co * C + ci) * 3 + k
        for (let co = 0; co < C; co++) {
          let sum = cb[co];
          const wRow = co * C * 3;
          for (let ci = 0; ci < C; ci++) {
            const wi = wRow + ci * 3;
            sum += cw[wi] * ring[rBase2 + ci] + cw[wi + 1] * ring[rBase1 + ci] + cw[wi + 2] * ring[rBase0 + ci];
          }
          const zv = Math.tanh(sum);
          zTmp[co] = zv;
          acc[cBase + co] += zv;
        }

        // Residual 1x1 mix: cur += mw @ z + mb
        for (let co = 0; co < C; co++) {
          let sum = mb[co];
          const mRow = co * C;
          for (let ci = 0; ci < C; ci++) {
            sum += mw[mRow + ci] * zTmp[ci];
          }
          cur[cBase + co] += sum;
        }
      }
    }

    // 3. Readout head + residual skip + safety soft-clip guard
    const xGated = this.xGated;
    for (let t = 0; t < n; t++) {
      let sum = headB + skip * xGated[t];
      const base = t * C;
      for (let c = 0; c < C; c++) sum += headW[c] * acc[base + c];
      // Guard against runaway speakers while preserving normal levels cleanly
      if (sum > 1.5 || sum < -1.5) sum = Math.tanh(sum * 0.65) * 1.5;
      outL[t] = sum;
      if (outR) outR[t] = sum;
    }

    this.pos = (this.pos + n) & MASK;
    return true;
  }
}

registerProcessor("nam-nano-processor", NAMNanoProcessor);
`;

class PedaLMLiveEngine {
  constructor() {
    this.ctx = null;
    this.workletReady = false;
    this.workletNode = null;
    this.inputGain = null;
    this.postFirConv = null;
    this.postFirGain = null;
    this.revDryGain = null;
    this.revWetConv = null;
    this.revWetGain = null;
    this.outGain = null;
    this.inAnalyser = null;
    this.outAnalyser = null;

    this.micStream = null;
    this.micSource = null;
    this.splitter = null;
    this.chanGainL = null;
    this.chanGainR = null;
    this.diBufferSource = null;

    this.currentPack = null;
    this._postFirBuf = null;
    this._reverbBuf = null;
    this._diracBuf = null;
    this.liveActive = false;
    this.diPlaying = false;
    this.bypass = false;
    this.channelMode = "ch1"; // 'ch1' | 'ch2' | 'mix'
    this.reverbMix = 1.0; // 1.0 = exact LV2 baked reverb balance
  }

  async ensureContext() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC({ latencyHint: "interactive", sampleRate: 48000 });
    }
    if (this.ctx.state === "suspended") await this.ctx.resume();

    if (!this.workletReady) {
      const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
      const url = URL.createObjectURL(blob);
      await this.ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      this.workletReady = true;

      // Build permanent processing chain once
      this.inputGain = this.ctx.createGain();
      this.inAnalyser = this.ctx.createAnalyser();
      this.inAnalyser.fftSize = 512;

      this.workletNode = new AudioWorkletNode(this.ctx, "nam-nano-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });

      this.postFirConv = this.ctx.createConvolver();
      this.postFirConv.normalize = false; // CRITICAL: preserve exact baked FIR calibration!
      this.postFirGain = this.ctx.createGain();

      this.revDryGain = this.ctx.createGain();
      this.revWetConv = this.ctx.createConvolver();
      this.revWetConv.normalize = false;
      this.revWetGain = this.ctx.createGain();

      this.outGain = this.ctx.createGain();
      this.outGain.gain.value = 0.85;
      this.outAnalyser = this.ctx.createAnalyser();
      this.outAnalyser.fftSize = 512;

      // Default bypass/passthrough buffers until a TonePack is loaded
      this.inputGain.connect(this.inAnalyser);
      this.inAnalyser.connect(this.workletNode);
      this.workletNode.connect(this.postFirConv);
      this.postFirConv.connect(this.postFirGain);

      this.postFirGain.connect(this.revDryGain);
      this.revDryGain.connect(this.outGain);

      this.postFirGain.connect(this.revWetConv);
      this.revWetConv.connect(this.revWetGain);
      this.revWetGain.connect(this.outGain);

      this.outGain.connect(this.outAnalyser);
      this.outAnalyser.connect(this.ctx.destination);
    }
  }

  async _decodeDataUri(dataUri) {
    const b64 = dataUri.split(",")[1];
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return await this.ctx.decodeAudioData(bytes.buffer);
  }

  _makeDiracBuffer() {
    const buf = this.ctx.createBuffer(2, 16, this.ctx.sampleRate);
    buf.getChannelData(0)[0] = 1.0;
    buf.getChannelData(1)[0] = 1.0;
    return buf;
  }

  async loadTonePack(pack) {
    await this.ensureContext();
    this.currentPack = pack;
    if (!this._diracBuf) this._diracBuf = this._makeDiracBuffer();
    this.workletNode.port.postMessage({ type: "load", weights: pack.nam_nano });

    this._postFirBuf = pack.post_fir_wav_b64 ? await this._decodeDataUri(pack.post_fir_wav_b64) : this._diracBuf;
    this._reverbBuf = pack.reverb_ir_wav_b64 ? await this._decodeDataUri(pack.reverb_ir_wav_b64) : null;
    this._syncRouting();
  }

  _syncRouting() {
    if (!this.ctx || !this.postFirConv) return;
    this.workletNode.port.postMessage({ type: "param", bypass: this.bypass });
    if (this.bypass || !this.currentPack) {
      this.postFirConv.normalize = false;
      this.postFirConv.buffer = this._diracBuf || this._makeDiracBuffer();
      this.postFirGain.gain.value = 1.0;
      this.revDryGain.gain.value = 1.0;
      this.revWetGain.gain.value = 0.0;
      return;
    }
    this.postFirConv.normalize = false;
    this.postFirConv.buffer = this._postFirBuf || this._diracBuf;
    this.postFirGain.gain.value = Number(this.currentPack.post_fir_gain || 1.0);
    if (this._reverbBuf) {
      this.revWetConv.normalize = false;
      this.revWetConv.buffer = this._reverbBuf;
      this._applyReverbMix();
    } else {
      this.revDryGain.gain.value = 1.0;
      this.revWetGain.gain.value = 0.0;
    }
  }

  _applyReverbMix() {
    if (!this.currentPack || !this.currentPack.reverb_ir_wav_b64 || this.bypass) {
      this.revDryGain.gain.value = 1.0;
      this.revWetGain.gain.value = 0.0;
      return;
    }
    // Note: baked reverb_ir already includes the LV2 reverb's dry+wet blend!
    // reverbMix=1.0 -> 100% authentic LV2 reverb output; reverbMix=0.0 -> dry pre-reverb core.
    const m = Math.max(0, Math.min(1.5, this.reverbMix));
    this.revDryGain.gain.value = Math.max(0, 1.0 - m);
    this.revWetGain.gain.value = m * Number(this.currentPack.reverb_gain || 1.0);
  }

  setInputGainDb(db) {
    if (this.inputGain) this.inputGain.gain.value = Math.pow(10, db / 20);
  }

  setOutputVol(v) {
    if (this.outGain) this.outGain.gain.value = Math.max(0, Math.min(2.0, v));
  }

  setGateDb(db) {
    if (this.workletNode) this.workletNode.port.postMessage({ type: "param", gateDb: db });
  }

  setReverbMix(mix) {
    this.reverbMix = mix;
    if (this.ctx) this._applyReverbMix();
  }

  setBypass(flag) {
    this.bypass = !!flag;
    this._syncRouting();
  }

  async listInputDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    const devs = await navigator.mediaDevices.enumerateDevices();
    return devs.filter(d => d.kind === "audioinput");
  }

  setChannelMode(mode) {
    this.channelMode = mode;
    if (!this.chanGainL || !this.chanGainR) return;
    if (mode === "ch1") { this.chanGainL.gain.value = 1.0; this.chanGainR.gain.value = 0.0; }
    else if (mode === "ch2") { this.chanGainL.gain.value = 0.0; this.chanGainR.gain.value = 1.0; }
    else { this.chanGainL.gain.value = 0.7; this.chanGainR.gain.value = 0.7; }
  }

  async startLiveInput(deviceId = "") {
    this.stopDiTest();
    await this.ensureContext();
    this.stopLiveInput();

    const audioConstraints = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: { ideal: 2 },
      sampleRate: { ideal: 48000 },
    };
    if (deviceId) audioConstraints.deviceId = { exact: deviceId };

    this.micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    this.micSource = this.ctx.createMediaStreamSource(this.micStream);
    this.splitter = this.ctx.createChannelSplitter(2);
    this.chanGainL = this.ctx.createGain();
    this.chanGainR = this.ctx.createGain();
    this.setChannelMode(this.channelMode);

    this.micSource.connect(this.splitter);
    this.splitter.connect(this.chanGainL, 0);
    this.splitter.connect(this.chanGainR, 1);
    this.chanGainL.connect(this.inputGain);
    this.chanGainR.connect(this.inputGain);

    this.workletNode.port.postMessage({ type: "reset" });
    this.liveActive = true;
    const latMs = ((this.ctx.baseLatency || 0) + (this.ctx.outputLatency || 0)) * 1000;
    return { sampleRate: this.ctx.sampleRate, latencyMs: Math.round(latMs) };
  }

  stopLiveInput() {
    if (this.micSource) { try { this.micSource.disconnect(); } catch {} this.micSource = null; }
    if (this.splitter) { try { this.splitter.disconnect(); } catch {} this.splitter = null; }
    if (this.chanGainL) { try { this.chanGainL.disconnect(); } catch {} this.chanGainL = null; }
    if (this.chanGainR) { try { this.chanGainR.disconnect(); } catch {} this.chanGainR = null; }
    if (this.micStream) {
      this.micStream.getTracks().forEach(t => t.stop());
      this.micStream = null;
    }
    this.liveActive = false;
  }

  async playDiThroughBaked(dryDataUri, onEnded) {
    this.stopDiTest();
    await this.ensureContext();
    const buf = await this._decodeDataUri(dryDataUri);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.inputGain);
    this.workletNode.port.postMessage({ type: "reset" });
    this.diBufferSource = src;
    this.diPlaying = true;
    src.onended = () => {
      this.diPlaying = false;
      this.diBufferSource = null;
      if (onEnded) onEnded();
    };
    src.start(0);
  }

  stopDiTest() {
    if (this.diBufferSource) {
      try { this.diBufferSource.stop(); this.diBufferSource.disconnect(); } catch {}
      this.diBufferSource = null;
    }
    this.diPlaying = false;
  }

  getLevels() {
    const _rms = (an) => {
      if (!an) return 0;
      const arr = new Float32Array(an.fftSize);
      an.getFloatTimeDomainData(arr);
      let s = 0;
      for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
      return Math.min(1, Math.sqrt(s / arr.length) * 3.2);
    };
    return { inLvl: _rms(this.inAnalyser), outLvl: _rms(this.outAnalyser) };
  }
}

window.pedaLMLive = new PedaLMLiveEngine();
window.PedaLMLive = window.pedaLMLive;
window.AmpLMLive = window.pedaLMLive;
