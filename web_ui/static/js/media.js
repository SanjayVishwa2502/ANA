/**
 * Ambient Nursing Ally (ANA) — Browser Audio (16kHz PCM WAV) & Webcam Capture
 * Uses WebAudio PCM WAV encoding so backend soundfile/scipy loaders decode reliably,
 * with MediaRecorder fallback and File-to-base64 helpers.
 */

import { stripDataUriPrefix } from "./api.js";

export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      if (typeof reader.result === "string") {
        resolve(stripDataUriPrefix(reader.result));
      } else {
        reject(new Error("Unable to convert media blob to base64."));
      }
    };
    reader.onerror = () => reject(reader.error || new Error("FileReader error."));
    reader.readAsDataURL(blob);
  });
}

function encodeFloat32ToWavBlob(chunks, sampleRate) {
  let totalLength = 0;
  for (const chunk of chunks) {
    totalLength += chunk.length;
  }
  const buffer = new ArrayBuffer(44 + totalLength * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalLength * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, totalLength * 2, true);

  let offset = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i += 1) {
      const s = Math.max(-1, Math.min(1, chunk[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
  }

  return new Blob([view], { type: "audio/wav" });
}

export class ClinicalAudioRecorder {
  constructor({ canvas = null, onTick = null, onStateChange = null } = {}) {
    this.canvas = canvas;
    this.ctx = canvas ? canvas.getContext("2d") : null;
    this.onTick = onTick;
    this.onStateChange = onStateChange;

    this.isRecording = false;
    this.stream = null;
    this.audioContext = null;
    this.sourceNode = null;
    this.analyser = null;
    this.processorNode = null;
    this.chunks = [];
    this.startTime = 0;
    this.timerId = null;
    this.rafId = null;
    this.mediaRecorder = null;
    this.mediaChunks = [];

    this.drawIdleWaveform();
  }

  drawIdleWaveform() {
    if (!this.canvas || !this.ctx) return;
    const { width, height } = this.canvas;
    this.ctx.clearRect(0, 0, width, height);
    this.ctx.strokeStyle = "#3b82a6";
    this.ctx.lineWidth = 1.6;
    this.ctx.beginPath();
    const mid = height / 2;
    for (let x = 0; x < width; x += 4) {
      const env = Math.sin((x / width) * Math.PI);
      const amp = Math.sin(x * 0.24) * 14 * env + Math.cos(x * 0.11) * 5 * env;
      if (x === 0) this.ctx.moveTo(x, mid + amp);
      else this.ctx.lineTo(x, mid + amp);
    }
    this.ctx.stroke();
  }

  _drawLiveWaveform() {
    if (!this.isRecording || !this.analyser || !this.canvas || !this.ctx) return;
    const bufLen = this.analyser.frequencyBinCount;
    const data = new Uint8Array(bufLen);

    const frame = () => {
      if (!this.isRecording) return;
      this.rafId = requestAnimationFrame(frame);
      this.analyser.getByteTimeDomainData(data);

      const { width, height } = this.canvas;
      this.ctx.clearRect(0, 0, width, height);
      this.ctx.strokeStyle = "#0e7490";
      this.ctx.lineWidth = 2;
      this.ctx.beginPath();

      const slice = width / bufLen;
      let x = 0;
      for (let i = 0; i < bufLen; i += 1) {
        const v = data[i] / 128.0;
        const y = (v * height) / 2;
        if (i === 0) this.ctx.moveTo(x, y);
        else this.ctx.lineTo(x, y);
        x += slice;
      }
      this.ctx.stroke();
    };
    frame();
  }

  async start() {
    if (this.isRecording) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture is not supported in this browser.");
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
      },
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      this.audioContext = new AudioCtx({ sampleRate: 16000 });
      this.sourceNode = this.audioContext.createMediaStreamSource(this.stream);
      this.analyser = this.audioContext.createAnalyser();
      this.analyser.fftSize = 512;
      this.processorNode = this.audioContext.createScriptProcessor(4096, 1, 1);
      this.chunks = [];

      this.processorNode.onaudioprocess = (event) => {
        if (!this.isRecording) return;
        this.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };

      this.sourceNode.connect(this.analyser);
      this.analyser.connect(this.processorNode);
      this.processorNode.connect(this.audioContext.destination);
    } else if (window.MediaRecorder) {
      this.mediaChunks = [];
      this.mediaRecorder = new MediaRecorder(this.stream);
      this.mediaRecorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) this.mediaChunks.push(ev.data);
      };
      this.mediaRecorder.start();
    }

    this.isRecording = true;
    this.startTime = Date.now();
    this.timerId = setInterval(() => {
      if (this.onTick) {
        const sec = Math.floor((Date.now() - this.startTime) / 1000);
        const mm = String(Math.floor(sec / 60)).padStart(2, "0");
        const ss = String(sec % 60).padStart(2, "0");
        this.onTick(`${mm}:${ss}`);
      }
    }, 250);

    this._drawLiveWaveform();
    if (this.onStateChange) this.onStateChange(true);
  }

  async stop() {
    if (!this.isRecording) return null;
    this.isRecording = false;

    if (this.timerId) clearInterval(this.timerId);
    if (this.rafId) cancelAnimationFrame(this.rafId);

    let blob = null;
    if (this.audioContext) {
      const rate = this.audioContext.sampleRate || 16000;
      if (this.processorNode) this.processorNode.disconnect();
      if (this.analyser) this.analyser.disconnect();
      if (this.sourceNode) this.sourceNode.disconnect();
      blob = encodeFloat32ToWavBlob(this.chunks, rate);
      await this.audioContext.close().catch(() => {});
      this.audioContext = null;
    } else if (this.mediaRecorder) {
      blob = await new Promise((resolve) => {
        this.mediaRecorder.onstop = () => {
          resolve(new Blob(this.mediaChunks, { type: this.mediaRecorder.mimeType || "audio/webm" }));
        };
        this.mediaRecorder.stop();
      });
      this.mediaRecorder = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    this.drawIdleWaveform();
    if (this.onStateChange) this.onStateChange(false);

    if (!blob) return null;
    const base64 = await blobToBase64(blob);
    return { blob, base64 };
  }
}

export class ClinicalCameraCapture {
  constructor(videoElement) {
    this.video = videoElement;
    this.stream = null;
  }

  get isActive() {
    return Boolean(this.stream);
  }

  async start() {
    if (this.stream) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera capture is not supported in this browser.");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    if (this.video) {
      this.video.srcObject = this.stream;
      await this.video.play();
    }
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
    }
  }

  captureFrameBase64() {
    if (!this.video || !this.stream || !this.video.videoWidth) {
      throw new Error("Start the camera feed before capturing a frame.");
    }
    const canvas = document.createElement("canvas");
    canvas.width = this.video.videoWidth;
    canvas.height = this.video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(this.video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
    return {
      dataUrl,
      base64: stripDataUriPrefix(dataUrl),
    };
  }
}
