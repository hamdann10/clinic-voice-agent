/* Clinic voice agent browser client (vanilla ES2020, no build step, no CDN). */

(() => {
  "use strict";

  const VERSION = "0.1.0";
  const CAPTURE_RATE = 16000;
  const PLAYBACK_RATE = 24000;
  const DUCK_RMS = 0.07;
  const DUCK_BATCHES = 3;
  const DUCK_GAIN = 0.2;
  const DUCK_RESTORE_MS = 800;
  const HANGUP_DRAIN_MS = 5000;

  const DEMO_CALLER_PHONE = "+919876543210";
  const CALLER_PHONE = (() => {
    const configured =
      typeof window.CLINIC_CALLER_PHONE === "string"
        ? window.CLINIC_CALLER_PHONE.trim()
        : "";
    if (configured) {
      return configured;
    }
    const fromQuery = (
      new URLSearchParams(location.search).get("caller_phone") || ""
    ).trim();
    return fromQuery || DEMO_CALLER_PHONE;
  })();

  const STATE_LABELS = {
    idle: "Idle",
    connecting: "Connecting",
    listening: "Listening",
    thinking: "Thinking",
    speaking: "Speaking",
    error: "Error",
  };

  const WAKE_STATES = ["connecting", "listening", "thinking", "speaking"];

  const statusEl = document.getElementById("status");
  const statusLabelEl = statusEl.querySelector(".label");
  const startBtn = document.getElementById("start-btn");
  const stopBtn = document.getElementById("stop-btn");
  const transcriptEl = document.getElementById("transcript");
  const metricsEl = document.getElementById("metrics");
  const errorEl = document.getElementById("error");

  let ws = null;
  let micStream = null;
  let captureCtx = null;
  let playbackCtx = null;
  let captureNode = null;
  let playerNode = null;
  let playerGain = null;

  let state = "idle";
  let currentTurnId = 0;
  let playingTurnId = 0;
  let drainedTurnId = null;
  let pendingPlaybackTurn = null;
  let loudBatches = 0;
  let ducked = false;
  let duckTimer = null;
  let stopRequested = false;
  let fatalError = false;
  let hangupPending = false;
  let hangupTimer = null;

  window.__voiceAgent = { version: VERSION, state: "idle" };

  function setState(next) {
    if (!STATE_LABELS[next]) {
      return;
    }
    state = next;
    statusEl.dataset.state = next;
    statusLabelEl.textContent = STATE_LABELS[next];
    window.__voiceAgent.state = next;
    if (next !== "speaking") {
      loudBatches = 0;
    }
  }

  function showError(message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  }

  function clearError() {
    errorEl.textContent = "";
    errorEl.hidden = true;
  }

  function sendJson(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  function createContext(rate) {
    try {
      return new AudioContext({ sampleRate: rate, latencyHint: "interactive" });
    } catch (_error) {
      return new AudioContext();
    }
  }

  function restoreGain() {
    ducked = false;
    loudBatches = 0;
    if (duckTimer !== null) {
      clearTimeout(duckTimer);
      duckTimer = null;
    }
    if (playerGain) {
      playerGain.gain.value = 1;
    }
  }

  function duckGain() {
    ducked = true;
    if (playerGain) {
      playerGain.gain.value = DUCK_GAIN;
    }
    if (duckTimer !== null) {
      clearTimeout(duckTimer);
    }
    duckTimer = setTimeout(() => {
      duckTimer = null;
      restoreGain();
    }, DUCK_RESTORE_MS);
  }

  function trackLevel(rms) {
    if (state !== "speaking") {
      loudBatches = 0;
      return;
    }
    if (rms > DUCK_RMS) {
      loudBatches += 1;
    } else {
      loudBatches = 0;
    }
    if (!ducked && loudBatches >= DUCK_BATCHES) {
      duckGain();
    }
  }

  function onCaptureMessage(event) {
    const data = event.data;
    if (data instanceof ArrayBuffer) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(data);
      }
      return;
    }
    if (data && typeof data.rms === "number") {
      trackLevel(data.rms);
    }
  }

  function onPlayerMessage(event) {
    const data = event.data;
    if (!data || data.type !== "drained") {
      return;
    }
    if (pendingPlaybackTurn !== null) {
      const turnId = pendingPlaybackTurn;
      pendingPlaybackTurn = null;
      finishPlayback(turnId);
      if (hangupPending) {
        finishHangup();
      }
      return;
    }
    drainedTurnId = playingTurnId;
    if (hangupPending) {
      finishHangup();
    }
  }

  function finishPlayback(turnId) {
    sendJson({ type: "playback_done", turn_id: turnId });
    restoreGain();
    setState("listening");
  }

  function onAudioEnd(turnId) {
    if (drainedTurnId === turnId) {
      drainedTurnId = null;
      finishPlayback(turnId);
      return;
    }
    pendingPlaybackTurn = turnId;
  }

  function onClear(turnId) {
    if (playerNode) {
      playerNode.port.postMessage({ type: "clear" });
    }
    currentTurnId = turnId + 1;
    if (pendingPlaybackTurn !== null && pendingPlaybackTurn <= turnId) {
      pendingPlaybackTurn = null;
    }
    drainedTurnId = null;
    restoreGain();
    if (state === "speaking") {
      setState("listening");
    }
  }

  function handleServerAudio(buffer) {
    if (!playerNode || buffer.byteLength <= 4) {
      return;
    }
    if ((buffer.byteLength - 4) % 2 !== 0) {
      return;
    }
    const view = new DataView(buffer);
    const turnId = view.getUint32(0, true);
    if (turnId < currentTurnId) {
      return;
    }
    const sampleCount = (buffer.byteLength - 4) >> 1;
    const pcm = new Int16Array(buffer, 4, sampleCount);
    const samples = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i += 1) {
      samples[i] = pcm[i] / 32768;
    }
    playerNode.port.postMessage({ type: "push", turnId, samples }, [
      samples.buffer,
    ]);
  }

  function addTranscript(role, text, final, turnId) {
    let item = transcriptEl.querySelector(
      `li[data-role="${role}"][data-turn="${turnId}"][data-final="false"]`
    );
    if (!item) {
      item = document.createElement("li");
      item.className = role === "assistant" ? "assistant" : "user";
      item.dataset.role = role;
      item.dataset.turn = String(turnId);
      transcriptEl.appendChild(item);
    }
    item.textContent = text;
    item.dataset.final = final ? "true" : "false";
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }

  function renderMetrics(metrics) {
    const format = (value) =>
      typeof value === "number" ? `${Math.round(value)}ms` : "\u2014";
    metricsEl.textContent = [
      `Turn ${metrics.turn_id}`,
      `STT ${format(metrics.stt_ms)}`,
      `LLM ${format(metrics.llm_first_token_ms)}`,
      `Tool ${format(metrics.tool_ms)}`,
      `TTS ${format(metrics.tts_first_audio_ms)}`,
      `E2E ${format(metrics.e2e_ms)}`,
    ].join(" \u00b7 ");
  }

  function onServerError(event) {
    showError(event.message || event.code);
    if (event.fatal) {
      fatalError = true;
      setState("error");
    }
  }

  function onServerHangup(event) {
    // A normal "we are done" close: no error banner, just stop cleanly.
    window.__voiceAgent.lastHangup =
      event && event.reason ? event.reason : "completed";
    hangupPending = true;
    if (pendingPlaybackTurn !== null) {
      // pcm-player still holds buffered goodbye audio: let it drain first so
      // the last words are never clipped, guarded by a short safety timeout.
      if (hangupTimer !== null) {
        clearTimeout(hangupTimer);
      }
      hangupTimer = setTimeout(finishHangup, HANGUP_DRAIN_MS);
      return;
    }
    finishHangup();
  }

  function finishHangup() {
    if (!hangupPending) {
      return;
    }
    hangupPending = false;
    if (hangupTimer !== null) {
      clearTimeout(hangupTimer);
      hangupTimer = null;
    }
    stopRequested = true;
    pendingPlaybackTurn = null;
    drainedTurnId = null;
    if (duckTimer !== null) {
      clearTimeout(duckTimer);
      duckTimer = null;
    }
    ducked = false;
    loudBatches = 0;
    if (ws) {
      const socket = ws;
      ws = null;
      try {
        socket.close();
      } catch (_error) {
        /* already closing */
      }
    }
    void cleanupAudio();
    startBtn.disabled = false;
    stopBtn.disabled = true;
    setState("idle");
  }

  function handleServerEvent(event) {
    switch (event.type) {
      case "session":
        break;
      case "state":
        setState(event.state);
        break;
      case "transcript":
        addTranscript(event.role, event.text, event.final, event.turn_id);
        break;
      case "audio_start":
        currentTurnId = Math.max(currentTurnId, event.turn_id);
        playingTurnId = event.turn_id;
        drainedTurnId = null;
        break;
      case "audio_end":
        onAudioEnd(event.turn_id);
        break;
      case "clear":
        onClear(event.turn_id);
        break;
      case "tool":
        break;
      case "metrics":
        renderMetrics(event);
        break;
      case "error":
        onServerError(event);
        break;
      case "hangup":
        onServerHangup(event);
        break;
      default:
        break;
    }
  }

  function onSocketMessage(event) {
    if (typeof event.data === "string") {
      handleServerEvent(JSON.parse(event.data));
      return;
    }
    handleServerAudio(event.data);
  }

  async function cleanupAudio() {
    if (micStream) {
      micStream.getTracks().forEach((track) => track.stop());
      micStream = null;
    }
    captureNode = null;
    playerNode = null;
    playerGain = null;
    if (captureCtx) {
      const context = captureCtx;
      captureCtx = null;
      try {
        await context.close();
      } catch (_error) {
        /* already closed */
      }
    }
    if (playbackCtx) {
      const context = playbackCtx;
      playbackCtx = null;
      try {
        await context.close();
      } catch (_error) {
        /* already closed */
      }
    }
  }

  function onSocketClose() {
    ws = null;
    hangupPending = false;
    if (hangupTimer !== null) {
      clearTimeout(hangupTimer);
      hangupTimer = null;
    }
    stopBtn.disabled = true;
    startBtn.disabled = false;
    ducked = false;
    loudBatches = 0;
    if (duckTimer !== null) {
      clearTimeout(duckTimer);
      duckTimer = null;
    }
    void cleanupAudio();
    if (fatalError) {
      return;
    }
    if (stopRequested) {
      stopRequested = false;
      setState("idle");
      return;
    }
    setState("idle");
  }

  async function start() {
    if (WAKE_STATES.includes(state)) {
      return;
    }
    clearError();
    fatalError = false;
    stopRequested = false;
    pendingPlaybackTurn = null;
    drainedTurnId = null;
    hangupPending = false;
    if (hangupTimer !== null) {
      clearTimeout(hangupTimer);
      hangupTimer = null;
    }
    currentTurnId = 0;
    playingTurnId = 0;
    stopBtn.disabled = true;
    startBtn.disabled = true;
    setState("connecting");

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Microphone access is not available in this browser.");
      }
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      captureCtx = createContext(CAPTURE_RATE);
      playbackCtx = createContext(PLAYBACK_RATE);
      await captureCtx.audioWorklet.addModule("worklets.js");
      await playbackCtx.audioWorklet.addModule("worklets.js");

      const source = captureCtx.createMediaStreamSource(micStream);
      captureNode = new AudioWorkletNode(captureCtx, "pcm-capture", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        channelCount: 1,
        channelCountMode: "explicit",
      });
      captureNode.port.onmessage = onCaptureMessage;
      const mute = captureCtx.createGain();
      mute.gain.value = 0;
      source.connect(captureNode);
      captureNode.connect(mute);
      mute.connect(captureCtx.destination);

      playerNode = new AudioWorkletNode(playbackCtx, "pcm-player", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        channelCount: 1,
        channelCountMode: "explicit",
      });
      playerNode.port.onmessage = onPlayerMessage;
      playerGain = playbackCtx.createGain();
      playerGain.gain.value = 1;
      playerNode.connect(playerGain);
      playerGain.connect(playbackCtx.destination);

      await Promise.all([captureCtx.resume(), playbackCtx.resume()]);

      const scheme = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${scheme}://${location.host}/ws`);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => {
        sendJson({
          type: "start",
          sample_rate: CAPTURE_RATE,
          encoding: "linear16",
          client_version: VERSION,
          caller_phone: CALLER_PHONE,
        });
        stopBtn.disabled = false;
      };
      ws.onmessage = onSocketMessage;
      ws.onerror = () => {
        showError("Connection to the clinic agent failed.");
      };
      ws.onclose = onSocketClose;
    } catch (error) {
      showError(error && error.message ? error.message : "Could not start audio.");
      setState("error");
      startBtn.disabled = false;
      stopBtn.disabled = true;
      await cleanupAudio();
    }
  }

  function stop() {
    stopRequested = true;
    sendJson({ type: "stop" });
    if (ws) {
      try {
        ws.close();
      } catch (_error) {
        /* already closing */
      }
      ws = null;
    }
    pendingPlaybackTurn = null;
    drainedTurnId = null;
    hangupPending = false;
    if (hangupTimer !== null) {
      clearTimeout(hangupTimer);
      hangupTimer = null;
    }
    if (duckTimer !== null) {
      clearTimeout(duckTimer);
      duckTimer = null;
    }
    ducked = false;
    loudBatches = 0;
    void cleanupAudio();
    startBtn.disabled = false;
    stopBtn.disabled = true;
    setState("idle");
  }

  startBtn.addEventListener("click", () => {
    void start();
  });
  stopBtn.addEventListener("click", stop);

  setState("idle");
})();
