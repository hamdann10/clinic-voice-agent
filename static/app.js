/* Dero Skin Clinic demo client (vanilla ES2020, no build step, no CDN). */

(() => {
  "use strict";

  const VERSION = "0.1.0";
  const CAPTURE_RATE = 16000;
  const PLAYBACK_RATE = 24000;
  const DUCK_RMS = 0.07;
  const DUCK_BATCHES = 3;
  const DUCK_GAIN = 0.2;
  const DUCK_RESTORE_MS = 800;
  // Speakerphone echo protection while AI audio is playing/cooling down.
  // Tune these after testing on a real speakerphone.
  const BARGE_IN_RMS_THRESHOLD = 0.05;
  const BARGE_IN_HOLD_FRAMES = 2;
  const ECHO_COOLDOWN_MS = 200;
  const HANGUP_DRAIN_MS = 5000;
  const DEFAULT_PHONE = "9876543210";

  const STATE_LABELS = {
    idle: "Ready",
    connecting: "Connecting\u2026",
    listening: "Listening\u2026",
    thinking: "Thinking\u2026",
    speaking: "Speaking\u2026",
    error: "Call ended",
  };

  const preCallView = document.getElementById("pre-call");
  const activeView = document.getElementById("active-call");
  const postCallView = document.getElementById("post-call");
  const callBtn = document.getElementById("call-btn");
  const newCallBtn = document.getElementById("new-call-btn");
  const endBtn = document.getElementById("end-btn");
  const muteBtn = document.getElementById("mute-btn");
  const muteLabel = document.getElementById("mute-label");
  const phoneField = document.getElementById("phone-field");
  const phoneInput = document.getElementById("phone-input");
  const phoneError = document.getElementById("phone-error");
  const timerEl = document.getElementById("timer");
  const postDurationEl = document.getElementById("post-duration");
  const statusEl = document.getElementById("call-status");
  const statusTextEl = statusEl.querySelector(".status-text");
  const ringEl = document.getElementById("audio-ring");
  const callErrorEl = document.getElementById("call-error");
  const errorEl = document.getElementById("error");

  let ws = null;
  let micStream = null;
  let captureCtx = null;
  let playbackCtx = null;
  let captureNode = null;
  let playerNode = null;
  let playerGain = null;
  let wakeLock = null;

  let state = "idle";
  let currentTurnId = 0;
  let playingTurnId = 0;
  let drainedTurnId = null;
  let pendingPlaybackTurn = null;
  let loudBatches = 0;
  let ducked = false;
  let duckTimer = null;
  let echoCooldownUntil = 0;
  let bargeInHoldRemaining = 0;
  let stopRequested = false;
  let fatalError = false;
  let hangupPending = false;
  let hangupTimer = null;

  let callActive = false;
  let socketOpened = false;
  let callStartedAt = null;
  let timerHandle = null;
  let muted = false;
  let ringFrame = null;
  let ringLevel = 0;
  let ringTarget = 0;

  window.__voiceAgent = { version: VERSION, state: "idle" };

  function readDigits(raw) {
    let digits = String(raw || "").replace(/\D/g, "");
    if (digits.length > 10 && digits.startsWith("91")) {
      digits = digits.slice(2);
    }
    if (digits.length === 11 && digits.startsWith("0")) {
      digits = digits.slice(1);
    }
    return digits.slice(0, 10);
  }

  function initialPhoneDigits() {
    const configured =
      typeof window.CLINIC_CALLER_PHONE === "string"
        ? window.CLINIC_CALLER_PHONE
        : "";
    const fromQuery =
      new URLSearchParams(location.search).get("caller_phone") || "";
    const digits = readDigits(configured || fromQuery || DEFAULT_PHONE);
    return /^[6-9]\d{9}$/.test(digits) ? digits : DEFAULT_PHONE;
  }

  function clearPhoneError() {
    phoneField.classList.remove("invalid");
    phoneInput.removeAttribute("aria-invalid");
    phoneError.hidden = true;
  }

  function showPhoneError() {
    phoneField.classList.add("invalid");
    phoneInput.setAttribute("aria-invalid", "true");
    phoneError.hidden = false;
  }

  function validatePhone() {
    const digits = readDigits(phoneInput.value);
    phoneInput.value = digits;
    if (!/^[6-9]\d{9}$/.test(digits)) {
      showPhoneError();
      phoneInput.focus();
      return "";
    }
    clearPhoneError();
    return digits;
  }

  function showView(name) {
    const views = {
      "pre-call": preCallView,
      "active-call": activeView,
      "post-call": postCallView,
    };
    Object.entries(views).forEach(([key, element]) => {
      const active = key === name;
      element.hidden = !active;
      element.classList.toggle("is-active", active);
    });
  }

  function setState(next) {
    if (!STATE_LABELS[next]) {
      return;
    }
    state = next;
    statusEl.dataset.state = next;
    statusTextEl.textContent = STATE_LABELS[next];
    ringEl.dataset.state = next;
    window.__voiceAgent.state = next;
    if (next !== "speaking") {
      loudBatches = 0;
    }
  }

  function showError(message) {
    const text = message || "Something went wrong.";
    errorEl.textContent = text;
    errorEl.hidden = false;
    callErrorEl.textContent = text;
    callErrorEl.hidden = false;
  }

  function clearError() {
    errorEl.textContent = "";
    errorEl.hidden = true;
    callErrorEl.textContent = "";
    callErrorEl.hidden = true;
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

  function resumeContext(context) {
    if (!context) {
      return Promise.resolve();
    }
    try {
      const result = context.resume();
      return result && typeof result.then === "function"
        ? result.catch(() => {})
        : Promise.resolve();
    } catch (_error) {
      return Promise.resolve();
    }
  }

  function primeAudio() {
    // Creating and resuming the contexts in the click gesture is what makes
    // iOS Safari and Android Chrome allow audio on the very first call.
    if (!captureCtx || captureCtx.state === "closed") {
      captureCtx = createContext(CAPTURE_RATE);
    }
    if (!playbackCtx || playbackCtx.state === "closed") {
      playbackCtx = createContext(PLAYBACK_RATE);
    }
    return Promise.all([
      resumeContext(captureCtx),
      resumeContext(playbackCtx),
    ]);
  }

  async function requestWakeLock() {
    try {
      if (!("wakeLock" in navigator)) {
        return;
      }
      const lock = await navigator.wakeLock.request("screen");
      if (!callActive) {
        try {
          await lock.release();
        } catch (_error) {
          /* the call already ended */
        }
        return;
      }
      wakeLock = lock;
      lock.addEventListener("release", () => {
        wakeLock = null;
      });
    } catch (_error) {
      wakeLock = null;
    }
  }

  async function releaseWakeLock() {
    if (!wakeLock) {
      return;
    }
    const lock = wakeLock;
    wakeLock = null;
    try {
      await lock.release();
    } catch (_error) {
      /* the browser may already have released it */
    }
  }

  function formatClock(totalSeconds) {
    const safe = Math.max(0, Math.floor(totalSeconds));
    const minutes = Math.floor(safe / 60);
    const seconds = safe % 60;
    return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(
      2,
      "0"
    )}`;
  }

  function elapsedSeconds() {
    return callStartedAt === null
      ? 0
      : (Date.now() - callStartedAt) / 1000;
  }

  function startTimer() {
    if (timerHandle !== null) {
      return;
    }
    callStartedAt = Date.now();
    timerEl.textContent = "00:00";
    timerHandle = window.setInterval(() => {
      timerEl.textContent = formatClock(elapsedSeconds());
    }, 1000);
  }

  function stopTimer() {
    if (timerHandle !== null) {
      window.clearInterval(timerHandle);
      timerHandle = null;
    }
  }

  function pushLevel(level) {
    ringTarget = Math.max(0, Math.min(1, level));
  }

  function animateRing() {
    if (!callActive) {
      ringFrame = null;
      return;
    }
    if (state === "speaking") {
      ringTarget = Math.max(ringTarget, 0.18);
    }
    ringLevel += (ringTarget - ringLevel) * 0.18;
    ringTarget *= 0.92;
    ringEl.style.setProperty("--level", ringLevel.toFixed(3));
    ringFrame = window.requestAnimationFrame(animateRing);
  }

  function startRing() {
    if (ringFrame !== null) {
      return;
    }
    ringLevel = 0;
    ringTarget = 0;
    ringFrame = window.requestAnimationFrame(animateRing);
  }

  function stopRing() {
    if (ringFrame !== null) {
      window.cancelAnimationFrame(ringFrame);
      ringFrame = null;
    }
    ringLevel = 0;
    ringTarget = 0;
    ringEl.style.setProperty("--level", "0");
  }

  function updateMuteButton() {
    muteBtn.classList.toggle("is-muted", muted);
    muteBtn.setAttribute("aria-pressed", muted ? "true" : "false");
    muteLabel.textContent = muted ? "Unmute" : "Mute";
  }

  function toggleMute() {
    if (!callActive) {
      return;
    }
    muted = !muted;
    if (micStream) {
      micStream.getAudioTracks().forEach((track) => {
        track.enabled = !muted;
      });
    }
    updateMuteButton();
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
    pushLevel(rms * 6);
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

  function pcmFrameRms(buffer) {
    const sampleCount = buffer.byteLength >> 1;
    if (sampleCount <= 0) {
      return 0;
    }
    const pcm = new Int16Array(buffer, 0, sampleCount);
    let sumSquares = 0;
    for (let i = 0; i < sampleCount; i += 1) {
      const value = pcm[i] / 32768;
      sumSquares += value * value;
    }
    return Math.sqrt(sumSquares / sampleCount);
  }

  function echoGateActive() {
    return state === "speaking" || performance.now() < echoCooldownUntil;
  }

  function startEchoCooldown() {
    echoCooldownUntil = performance.now() + ECHO_COOLDOWN_MS;
    bargeInHoldRemaining = 0;
  }

  function resetEchoGate() {
    echoCooldownUntil = 0;
    bargeInHoldRemaining = 0;
  }

  function onCaptureMessage(event) {
    const data = event.data;
    if (data instanceof ArrayBuffer) {
      if (echoGateActive()) {
        const rms = pcmFrameRms(data);
        if (rms >= BARGE_IN_RMS_THRESHOLD) {
          // Deliberate speech above threshold passes immediately; keep the
          // gate open briefly so syllable tails are not chopped.
          bargeInHoldRemaining = BARGE_IN_HOLD_FRAMES;
        } else if (bargeInHoldRemaining > 0) {
          bargeInHoldRemaining -= 1;
        } else {
          // Hold back soft speakerphone bleed during playback/cooldown.
          return;
        }
      } else {
        // Normal listening mode: stream microphone frames untouched.
        bargeInHoldRemaining = 0;
      }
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
    startEchoCooldown();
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
    startEchoCooldown();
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
    let sumSquares = 0;
    for (let i = 0; i < sampleCount; i += 1) {
      const value = pcm[i] / 32768;
      samples[i] = value;
      sumSquares += value * value;
    }
    if (sampleCount > 0) {
      pushLevel(Math.sqrt(sumSquares / sampleCount) * 6);
    }
    playerNode.port.postMessage({ type: "push", turnId, samples }, [
      samples.buffer,
    ]);
  }

  function onServerError(event) {
    showError(event.message || event.code);
    if (event.fatal) {
      fatalError = true;
      setState("error");
    }
  }

  function onServerHangup(event) {
    // A normal "we are done" close: let the goodbye audio drain, then summarise.
    window.__voiceAgent.lastHangup =
      event && event.reason ? event.reason : "completed";
    hangupPending = true;
    if (pendingPlaybackTurn !== null) {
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
    finishCall(true);
  }

  function handleServerEvent(event) {
    switch (event.type) {
      case "session":
        break;
      case "state":
        setState(event.state);
        break;
      case "transcript":
        // Deliberately not rendered: the demo is a phone call, not a chat.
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
    await releaseWakeLock();
  }

  function closeSocket() {
    if (!ws) {
      return;
    }
    const socket = ws;
    ws = null;
    try {
      socket.close();
    } catch (_error) {
      /* already closing */
    }
  }

  function beginCallUI() {
    clearError();
    clearPhoneError();
    callActive = true;
    socketOpened = false;
    fatalError = false;
    stopRequested = false;
    hangupPending = false;
    if (hangupTimer !== null) {
      clearTimeout(hangupTimer);
      hangupTimer = null;
    }
    currentTurnId = 0;
    playingTurnId = 0;
    pendingPlaybackTurn = null;
    drainedTurnId = null;
    resetEchoGate();
    muted = false;
    updateMuteButton();
    callBtn.disabled = true;
    setState("connecting");
    showView("active-call");
    startTimer();
    startRing();
  }

  function finishCall(showSummary) {
    if (!callActive) {
      return;
    }
    const duration = formatClock(elapsedSeconds());
    callActive = false;
    socketOpened = false;
    stopRequested = false;
    fatalError = false;
    hangupPending = false;
    stopTimer();
    stopRing();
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
    resetEchoGate();
    muted = false;
    updateMuteButton();
    closeSocket();
    void cleanupAudio();
    setState("idle");
    callBtn.disabled = false;
    if (showSummary) {
      postDurationEl.textContent = duration;
      showView("post-call");
    } else {
      showView("pre-call");
    }
    callStartedAt = null;
  }

  async function abortCall(message) {
    callActive = false;
    socketOpened = false;
    stopRequested = false;
    hangupPending = false;
    stopTimer();
    stopRing();
    if (hangupTimer !== null) {
      clearTimeout(hangupTimer);
      hangupTimer = null;
    }
    resetEchoGate();
    muted = false;
    updateMuteButton();
    closeSocket();
    await cleanupAudio();
    setState("error");
    showError(message || "Could not start the call.");
    callBtn.disabled = false;
    showView("pre-call");
    callStartedAt = null;
  }

  function onSocketClose() {
    ws = null;
    if (!callActive) {
      return;
    }
    if (hangupPending) {
      finishHangup();
      return;
    }
    // A connected call gets the summary; a failed handshake returns to the
    // dialler so the tester can retry without reloading.
    finishCall(socketOpened);
  }

  function stop() {
    if (!callActive) {
      return;
    }
    stopRequested = true;
    sendJson({ type: "stop" });
    finishCall(true);
  }

  function resetDemo() {
    clearError();
    clearPhoneError();
    phoneInput.value = "";
    callActive = false;
    socketOpened = false;
    stopRequested = false;
    fatalError = false;
    hangupPending = false;
    callStartedAt = null;
    resetEchoGate();
    stopTimer();
    stopRing();
    setState("idle");
    callBtn.disabled = false;
    showView("pre-call");
  }

  async function start(digits, primed) {
    if (callActive) {
      return;
    }
    beginCallUI();
    const callerPhone = `+91${digits}`;

    try {
      await primed;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Microphone access is not available in this browser.");
      }
      if (!captureCtx || captureCtx.state === "closed") {
        captureCtx = createContext(CAPTURE_RATE);
      }
      if (!playbackCtx || playbackCtx.state === "closed") {
        playbackCtx = createContext(PLAYBACK_RATE);
      }

      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      micStream.getAudioTracks().forEach((track) => {
        track.enabled = !muted;
      });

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
      void requestWakeLock();

      const scheme = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${scheme}://${location.host}/ws`);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => {
        socketOpened = true;
        // Exact /ws handshake contract: do not change these keys or values.
        sendJson({
          type: "start",
          sample_rate: CAPTURE_RATE,
          encoding: "linear16",
          client_version: VERSION,
          caller_phone: callerPhone,
        });
      };
      ws.onmessage = onSocketMessage;
      ws.onerror = () => {
        showError("Connection to the clinic agent failed.");
      };
      ws.onclose = onSocketClose;
    } catch (error) {
      await abortCall(
        error && error.message ? error.message : "Could not start audio."
      );
    }
  }

  phoneInput.value = initialPhoneDigits();

  phoneInput.addEventListener("input", () => {
    const digits = readDigits(phoneInput.value);
    if (phoneInput.value !== digits) {
      phoneInput.value = digits;
    }
    if (/^[6-9]\d{9}$/.test(digits)) {
      clearPhoneError();
    }
  });

  callBtn.addEventListener("click", () => {
    const digits = validatePhone();
    if (!digits) {
      return;
    }
    let primed;
    try {
      primed = primeAudio();
    } catch (_error) {
      primed = Promise.resolve();
    }
    void start(digits, primed);
  });

  endBtn.addEventListener("click", stop);
  muteBtn.addEventListener("click", toggleMute);
  newCallBtn.addEventListener("click", resetDemo);

  setState("idle");
  showView("pre-call");
  updateMuteButton();
})();
