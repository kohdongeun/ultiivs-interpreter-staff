// Injected into the meeting page before any page script runs.
//
// - Replaces the camera and microphone the meeting sees with a canvas showing
//   the avatar (frames pushed by the server) and an audio track carrying the
//   interpreter's synthesized voice.
// - Captures what the other participants say (remote WebRTC tracks and audio
//   the page plays through Web Audio), downsamples it to 16 kHz PCM and sends
//   it to the server for speech recognition.
// - While the interpreter is speaking, capture is paused (echo prevention).
//
// Transport: preferably a Playwright binding (window.__interpBridgeSend) straight to the bot
// process — no network, so Chrome's local-network-access rules and the meeting site's CSP cannot
// block it; the server answers through __interpBridge.receive(). Without the binding (page opened
// outside the bot) it falls back to a WebSocket. Binary payloads travel base64-encoded over the binding.
// Messages (same on both transports; the WebSocket form is ws(s)://<server>/bridge/<meeting_id>):
//   server -> page  binary: [0x01][JPEG]                 avatar video frame
//                   binary: [0x02][uint32 clip id][MP3]   speech to play
//                   text:   {"type":"capture","enabled":bool}
//   page -> server  binary: [0x10][int16 PCM, 16 kHz mono]
//                   text:   {"type":"hello"|"playback_started"|"playback_ended"|"log", ...}
(() => {
  if (window.__interpBridge) return;
  const CONFIG = window.__INTERP_BRIDGE_CONFIG__ || {};
  const WIDTH = 1280, HEIGHT = 720, TARGET_RATE = 16000;

  const AC = window.AudioContext || window.webkitAudioContext;
  const ctx = new AC({ sampleRate: 48000, latencyHint: "interactive" });
  const OriginalConnect = AudioNode.prototype.connect;

  // ---- Outgoing media: avatar video + interpreter voice ----------------------
  const canvas = document.createElement("canvas");
  canvas.width = WIDTH; canvas.height = HEIGHT;
  const g = canvas.getContext("2d");
  g.fillStyle = "#121a2e"; g.fillRect(0, 0, WIDTH, HEIGHT);
  const videoStream = canvas.captureStream(30);
  const voiceDest = ctx.createMediaStreamDestination();
  // Keep a near-silent signal flowing so the meeting never marks the mic as dead.
  const keepAlive = ctx.createConstantSource();
  const keepAliveGain = ctx.createGain();
  keepAliveGain.gain.value = 0.00001;
  OriginalConnect.call(keepAlive, keepAliveGain);
  OriginalConnect.call(keepAliveGain, voiceDest);
  keepAlive.start();

  let framesDrawn = 0;
  async function drawFrame(bytes) {
    try {
      const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }));
      g.drawImage(bitmap, 0, 0, WIDTH, HEIGHT);
      bitmap.close();
      framesDrawn++;
    } catch (e) { log("frame decode failed: " + e); }
  }

  let speaking = 0;
  async function playClip(id, bytes) {
    try {
      const buffer = await ctx.decodeAudioData(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
      if (ctx.state !== "running") await ctx.resume();
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      OriginalConnect.call(src, voiceDest);
      speaking++;
      src.onended = () => { speaking = Math.max(0, speaking - 1); send({ type: "playback_ended", id }); };
      src.start();
      send({ type: "playback_started", id, duration: buffer.duration });
    } catch (e) {
      log("audio decode failed: " + e);
      send({ type: "playback_ended", id, error: String(e) });
    }
  }

  const md = navigator.mediaDevices;
  const originalGUM = md && md.getUserMedia ? md.getUserMedia.bind(md) : null;
  if (md) {
    md.getUserMedia = async (constraints = {}) => {
      if (ctx.state !== "running") ctx.resume().catch(() => {});
      const stream = new MediaStream();
      if (constraints.audio) stream.addTrack(voiceDest.stream.getAudioTracks()[0].clone());
      if (constraints.video) stream.addTrack(videoStream.getVideoTracks()[0].clone());
      return stream;
    };
    md.enumerateDevices = async () => [
      { deviceId: "interp-mic", kind: "audioinput", label: "AI Interpreter Voice", groupId: "interp", toJSON() { return this; } },
      { deviceId: "interp-cam", kind: "videoinput", label: "AI Interpreter Avatar", groupId: "interp", toJSON() { return this; } },
      { deviceId: "default", kind: "audiooutput", label: "Default", groupId: "out", toJSON() { return this; } },
    ];
  }

  // ---- Capture: everything the other participants say ----------------------
  const mixer = ctx.createGain();
  let captureEnabled = true;
  let pcmCarry = [];
  const tapped = new WeakSet();

  // Downsample 48 kHz -> 16 kHz (average of 3 samples) and ship ~100 ms chunks.
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  processor.onaudioprocess = (ev) => {
    const input = ev.inputBuffer.getChannelData(0);
    if (!captureEnabled || speaking > 0 || !connected()) { pcmCarry = []; return; }
    const ratio = ctx.sampleRate / TARGET_RATE;
    const out = new Int16Array(Math.floor(input.length / ratio));
    for (let i = 0; i < out.length; i++) {
      let acc = 0; const start = Math.floor(i * ratio), end = Math.floor((i + 1) * ratio);
      for (let j = start; j < end; j++) acc += input[j];
      const v = Math.max(-1, Math.min(1, acc / (end - start)));
      out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    const msg = new Uint8Array(1 + out.byteLength);
    msg[0] = 0x10; msg.set(new Uint8Array(out.buffer), 1);
    sendBinary(msg);
  };
  OriginalConnect.call(mixer, processor);
  // A ScriptProcessor only runs when connected to an output; route it to a muted gain.
  const sink = ctx.createGain(); sink.gain.value = 0;
  OriginalConnect.call(processor, sink);
  OriginalConnect.call(sink, ctx.destination);

  const keepElements = [];
  function tapStream(stream, why) {
    for (const track of stream.getAudioTracks()) {
      if (tapped.has(track)) continue;
      tapped.add(track);
      const s = new MediaStream([track]);
      // Chrome only delivers remote WebRTC audio to Web Audio while it is also
      // attached to a media element, so keep a muted one alive.
      const el = new Audio(); el.muted = true; el.srcObject = s; el.play().catch(() => {});
      keepElements.push(el);
      OriginalConnect.call(ctx.createMediaStreamSource(s), mixer);
      log("capturing audio track (" + why + ")");
    }
  }

  // Remote WebRTC tracks (Google Meet and most WebRTC meetings).
  const NativePC = window.RTCPeerConnection;
  if (NativePC) {
    const PatchedPC = function (...args) {
      const pc = new NativePC(...args);
      pc.addEventListener("track", (e) => {
        if (e.track.kind === "audio") tapStream(e.streams[0] || new MediaStream([e.track]), "webrtc");
      });
      return pc;
    };
    PatchedPC.prototype = NativePC.prototype;
    Object.setPrototypeOf(PatchedPC, NativePC);
    window.RTCPeerConnection = PatchedPC;
    if (window.webkitRTCPeerConnection) window.webkitRTCPeerConnection = PatchedPC;
  }

  // Audio the page renders itself through Web Audio (e.g. the Zoom web client):
  // whenever a page node connects to its context's speakers, also tap it.
  const contextTaps = new WeakMap();
  AudioNode.prototype.connect = function (target, ...rest) {
    const result = OriginalConnect.call(this, target, ...rest);
    try {
      if (target instanceof AudioDestinationNode && this.context !== ctx) {
        let dest = contextTaps.get(this.context);
        if (!dest) {
          dest = this.context.createMediaStreamDestination();
          contextTaps.set(this.context, dest);
          tapStream(dest.stream, "webaudio");
        }
        OriginalConnect.call(this, dest);
      }
    } catch (e) { log("webaudio tap failed: " + e); }
    return result;
  };

  // Media elements playing remote streams.
  const srcObjectDesc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, "srcObject");
  if (srcObjectDesc && srcObjectDesc.set) {
    Object.defineProperty(HTMLMediaElement.prototype, "srcObject", {
      ...srcObjectDesc,
      set(value) {
        srcObjectDesc.set.call(this, value);
        if (value instanceof MediaStream && !keepElements.includes(this)) tapStream(value, "element");
      },
    });
  }

  // ---- Server connection -----------------------------------------------------
  let ws = null;
  let bindingReady = false;
  const hasBinding = () => typeof window.__interpBridgeSend === "function";
  const connected = () => bindingReady || (ws !== null && ws.readyState === 1);

  function b64encode(u8) {
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }
  function b64decode(str) {
    const s = atob(str), u8 = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
    return u8;
  }
  function send(obj) {
    const text = JSON.stringify(obj);
    if (bindingReady) window.__interpBridgeSend("text", text).catch(() => {});
    else if (ws && ws.readyState === 1) ws.send(text);
  }
  function sendBinary(u8) {
    if (bindingReady) window.__interpBridgeSend("bin", b64encode(u8)).catch(() => {});
    else if (ws && ws.readyState === 1) ws.send(u8);
  }
  function log(message) { console.log("[interp-bridge] " + message); send({ type: "log", message }); }

  function handleText(text) {
    const msg = JSON.parse(text);
    if (msg.type === "capture") captureEnabled = !!msg.enabled;
  }
  function handleBinary(bytes) {
    if (bytes[0] === 0x01) drawFrame(bytes.subarray(1));
    else if (bytes[0] === 0x02) {
      const id = new DataView(bytes.buffer, bytes.byteOffset + 1, 4).getUint32(0);
      playClip(id, bytes.subarray(5));
    }
  }
  const hello = () => send({
    type: "hello", href: location.href, top: window.top === window, sampleRate: ctx.sampleRate,
    transport: bindingReady ? "binding" : "websocket",
  });

  let attempts = 0;
  function connect() {
    if (hasBinding()) { bindingReady = true; hello(); return; }
    // The bot installs the binding before this script runs; give it a moment before falling back.
    if (attempts++ < 10 || !CONFIG.url) { setTimeout(connect, 200); return; }
    ws = new WebSocket(CONFIG.url);
    ws.binaryType = "arraybuffer";
    ws.onopen = hello;
    ws.onmessage = (ev) => (typeof ev.data === "string" ? handleText(ev.data) : handleBinary(new Uint8Array(ev.data)));
    ws.onclose = () => setTimeout(connect, 1000);
  }
  connect();

  // Browsers start audio contexts suspended until a user gesture; the bot launches
  // Chrome with autoplay allowed, but keep retrying just in case.
  const resume = () => { if (ctx.state !== "running") ctx.resume().catch(() => {}); };
  setInterval(resume, 1000);
  document.addEventListener("click", resume, true);

  window.__interpBridge = {
    // Server -> page over the binding transport.
    receive: (kind, data) => (kind === "bin" ? handleBinary(b64decode(data)) : handleText(data)),
    ctx, stats: () => ({ framesDrawn, speaking, captureEnabled, bindingReady, wsState: ws && ws.readyState, ctxState: ctx.state }),
    originalGetUserMedia: originalGUM,
  };
})();
