// Voice UI: raw mic capture (AudioWorklet) -> 16 kHz WAV, silence endpointing, noise-robust voice barge-in,
// streamed replies (text as it is written, audio sentence by sentence) and a radial visualizer.
(() => {
  const $ = (id) => document.getElementById(id);
  const micBtn = $("mic"), wrap = $("micWrap"), statusEl = $("status"), hintEl = $("hint");
  const logEl = $("log"), convoBody = $("convoBody"), emptyEl = $("empty"), player = $("player");
  const handsfree = $("handsfree"), interruptSel = $("interrupt"), voiceSel = $("voice");
  const modelSels = { stt: $("sttModel"), llm: $("llmModel"), tts: $("ttsModel") };
  const modelPrefs = () => Object.fromEntries(Object.entries(modelSels).map(([k, el]) => [k, el.value || null]));
  const latencyEl = $("latency"), langChip = $("langChip"), timerEl = $("timer"), endCallBtn = $("endCall");
  const settingsBtn = $("settingsBtn"), settingsEl = $("settings"), avatarEl = $("avatar"), agentNameEl = $("agentName");
  const canvas = $("viz"), g = canvas.getContext("2d");

  // ---- tuning ----
  const TARGET_SR = 16000;          // Sarvam STT works best at 16 kHz
  const SILENCE_MS = 800;           // end of turn after this much silence
  const NO_SPEECH_MS = 9000;        // give up listening if nobody speaks
  const MAX_TURN_MS = 25000;        // Sarvam REST STT accepts < 30 s
  const PREROLL_MS = 800;           // audio kept from before barge-in detection
  const BARGE_GRACE_MS = 450;       // ignore the first part of playback (used to measure echo)
  const FLATNESS_MAX = 0.5;         // speech has a peaky spectrum; steady noise (fan, traffic, hiss) is flat
  const IDLE_TIMEOUT_MS = 30000;    // abort a turn if the server sends nothing for this long
  const RETRY_DELAYS = [800, 2000]; // retries after a network failure / gateway error

  // Interrupt sensitivity. Speech must be in the voice band, louder than noise AND the agent's own echo,
  // speech-like (low spectral flatness), and sustained for minMs. A blip shorter than falseMs after the
  // interrupt is treated as a false alarm and the agent resumes.
  const PRESETS = {
    low:    { minMs: 650, floorMul: 6.0, minLevel: 0.050, echoMul: 3.5, falseMs: 900 },
    medium: { minMs: 450, floorMul: 4.5, minLevel: 0.035, echoMul: 3.0, falseMs: 700 },
    high:   { minMs: 300, floorMul: 3.5, minLevel: 0.025, echoMul: 2.4, falseMs: 500 },
  };
  const preset = () => PRESETS[interruptSel.value] || PRESETS.medium;
  const interruptOn = () => interruptSel.value !== "off";

  const LANG_NAMES = {
    "en-IN": "English", "hi-IN": "हिंदी", "bn-IN": "বাংলা", "gu-IN": "ગુજરાતી", "kn-IN": "ಕನ್ನಡ", "ml-IN": "മലയാളം",
    "mr-IN": "मराठी", "od-IN": "ଓଡ଼ିଆ", "pa-IN": "ਪੰਜਾਬੀ", "ta-IN": "தமிழ்", "te-IN": "తెలుగు",
  };
  const TONE_LABEL = { excited: "upbeat", warm: "warm", empathetic: "empathetic", neutral: "neutral", serious: "serious" };

  let state = "idle";               // idle | starting | listening | thinking | speaking
  let sessionId = null, agentName = "Simran";
  let preferredLang = null;         // call language once chosen (sent to STT for non-English)
  let ctx, stream, micAnalyser, vadAnalyser, playerAnalyser, workletNode, vbuf, fbuf, binLo, binHi;
  let recording = false, recChunks = [], recSamples = 0;
  let preroll = [], prerollSamples = 0;
  let vad = null;                   // listening endpointing state
  let floor = 0.008;                // background noise RMS (adaptive)
  let echoGain = 0.35;              // mic RMS / playback RMS when only the agent is talking (adaptive)
  let barge = null;                 // speaking-state barge-in detector
  let pendingInterrupt = null;      // {heard, at, byVoice, voicedMs} attached to the next request
  let playback = null;              // audio queue of the reply being spoken
  let turnSeq = 0, currentAbort = null;
  let ds = null;                    // downsampler state
  let callStart = 0, timerId = null;
  const freq = new Uint8Array(128), pwave = new Uint8Array(256);

  // ------------------------------------------------------------------ UI helpers
  const statusText = (s) => ({
    idle: sessionId ? "Tap the mic to reply" : `Tap the mic to talk to ${agentName}`,
    starting: "Connecting…",
    listening: "Listening…",
    thinking: "Thinking…",
    speaking: interruptOn() ? `${agentName} is speaking. Just talk to interrupt` : `${agentName} is speaking. Tap to interrupt`,
  }[s]);

  function setState(s, text) {
    state = s;
    document.body.dataset.state = s;
    wrap.classList.remove("listening", "thinking", "speaking");
    if (s !== "idle" && s !== "starting") wrap.classList.add(s);
    statusEl.textContent = text ?? statusText(s);
    micBtn.setAttribute("aria-label", s === "listening" ? "Stop and send" : s === "speaking" ? "Interrupt" : "Start talking");
  }

  const scrollDown = () => { convoBody.scrollTop = convoBody.scrollHeight; };

  function addRow(role, text = "", { tags = [], extra = "" } = {}) {
    emptyEl.hidden = true;
    const row = document.createElement("div");
    row.className = `row ${role} ${extra}`.trim();
    if (role === "agent") {
      const av = document.createElement("span");
      av.className = "avatar"; av.textContent = agentName[0]; av.setAttribute("aria-hidden", "true");
      row.appendChild(av);
    }
    const msg = document.createElement("div");
    msg.className = "msg";
    const body = document.createElement("span");
    body.className = "body"; body.textContent = text;
    msg.appendChild(body);
    row.appendChild(msg);
    logEl.appendChild(row);
    setTags(row, tags);
    scrollDown();
    return row;
  }

  function setTags(row, tags) {
    const msg = row.querySelector(".msg");
    msg.querySelector(".meta")?.remove();
    const list = tags.filter(Boolean);
    if (!list.length) return;
    const meta = document.createElement("span");
    meta.className = "meta";
    for (const t of list) {
      const s = document.createElement("span");
      s.className = "tag"; s.textContent = t.text || t; if (t.title) s.title = t.title;
      meta.appendChild(s);
    }
    msg.appendChild(meta);
  }

  function addNote(text) {
    emptyEl.hidden = true;
    const div = document.createElement("div");
    div.className = "note"; div.textContent = text;
    logEl.appendChild(div);
    scrollDown();
  }

  function showTyping() {
    hideTyping();
    const row = document.createElement("div");
    row.className = "row agent typing-row";
    row.innerHTML = `<span class="avatar" aria-hidden="true">${agentName[0]}</span><div class="msg"><span class="typing"><i></i><i></i><i></i></span></div>`;
    row.querySelector(".msg").style.padding = "0";
    logEl.appendChild(row);
    scrollDown();
  }
  const hideTyping = () => logEl.querySelector(".typing-row")?.remove();

  function setLanguage(lang) {
    if (!lang) return;
    preferredLang = lang;
    langChip.textContent = LANG_NAMES[lang] || lang;
    langChip.hidden = false;
  }

  function startTimer() {
    callStart = Date.now();
    timerEl.hidden = false; endCallBtn.hidden = false;
    clearInterval(timerId);
    const tick = () => {
      const s = Math.floor((Date.now() - callStart) / 1000);
      timerEl.textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
    };
    tick(); timerId = setInterval(tick, 1000);
  }

  function showLatency(ms, timings) {
    latencyEl.hidden = false;
    latencyEl.textContent = `Replied in ${(ms / 1000).toFixed(1)} s`;
    if (timings) {
      const parts = [timings.stt_ms ? `speech-to-text ${timings.stt_ms} ms` : "", `agent first words ${timings.agent_first_ms} ms`,
        `first audio ${timings.first_audio_ms} ms`].filter(Boolean);
      latencyEl.title = `Server: ${parts.join(" · ")}`;
    }
  }

  // ------------------------------------------------------------------ audio setup
  const WORKLET = `
    class Capture extends AudioWorkletProcessor {
      constructor() { super(); this.buf = new Float32Array(1024); this.n = 0; }
      process(inputs) {
        const ch = inputs[0] && inputs[0][0];
        if (ch) for (let i = 0; i < ch.length; i++) {
          this.buf[this.n++] = ch[i];
          if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.n = 0; }
        }
        return true;
      }
    }
    registerProcessor("capture", Capture);`;

  function ensureContext() {
    if (ctx) return;
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    playerAnalyser = ctx.createAnalyser();
    playerAnalyser.fftSize = 256;
    const src = ctx.createMediaElementSource(player);
    src.connect(playerAnalyser);
    playerAnalyser.connect(ctx.destination);
  }

  async function ensureMic() {
    ensureContext();
    if (ctx.state === "suspended") await ctx.resume();
    if (stream) return;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    const src = ctx.createMediaStreamSource(stream);
    micAnalyser = ctx.createAnalyser();
    micAnalyser.fftSize = 256;
    micAnalyser.smoothingTimeConstant = 0.6;
    src.connect(micAnalyser);

    // Voice-band analysis chain used only for detection: cuts rumble/hum below 250 Hz and hiss above 3.8 kHz.
    const hp = ctx.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 250;
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 3800;
    vadAnalyser = ctx.createAnalyser();
    vadAnalyser.fftSize = 1024;
    vadAnalyser.smoothingTimeConstant = 0;
    src.connect(hp).connect(lp).connect(vadAnalyser);
    vbuf = new Float32Array(vadAnalyser.fftSize);
    fbuf = new Float32Array(vadAnalyser.frequencyBinCount);
    const hz = ctx.sampleRate / vadAnalyser.fftSize;
    binLo = Math.ceil(300 / hz); binHi = Math.floor(3400 / hz);

    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await ctx.audioWorklet.addModule(url);
    workletNode = new AudioWorkletNode(ctx, "capture");
    const mute = ctx.createGain();
    mute.gain.value = 0;
    src.connect(workletNode);
    workletNode.connect(mute).connect(ctx.destination);   // keeps the node pulled by the graph
    ds = { ratio: ctx.sampleRate / TARGET_SR, pos: 0, acc: 0, cnt: 0 };
    workletNode.port.onmessage = (e) => onFrame(e.data);
  }

  // Average-decimate to 16 kHz (good enough for speech; input is already band-limited by the mic chain).
  function downsample(frame) {
    const out = new Float32Array(Math.ceil(frame.length / ds.ratio) + 1);
    let k = 0;
    for (let i = 0; i < frame.length; i++) {
      ds.acc += frame[i]; ds.cnt++; ds.pos += 1;
      if (ds.pos >= ds.ratio) { out[k++] = ds.acc / ds.cnt; ds.pos -= ds.ratio; ds.acc = 0; ds.cnt = 0; }
    }
    return out.subarray(0, k);
  }

  function frameRms(f) {
    let s = 0;
    for (let i = 0; i < f.length; i++) s += f[i] * f[i];
    return Math.sqrt(s / f.length);
  }

  function voiceLevel() {
    vadAnalyser.getFloatTimeDomainData(vbuf);
    return frameRms(vbuf);
  }

  // Spectral flatness over 300–3400 Hz: ~0.05–0.35 for voiced speech, ~0.5–1 for steady noise.
  function flatness() {
    vadAnalyser.getFloatFrequencyData(fbuf);
    let logSum = 0, sum = 0, n = 0;
    for (let i = binLo; i <= binHi; i++) {
      const pw = Math.pow(10, Math.max(-140, fbuf[i]) / 10) + 1e-14;
      logSum += Math.log(pw); sum += pw; n++;
    }
    return Math.exp(logSum / n) / (sum / n);
  }

  function trackFloor(level) {
    // follow noise quickly downward, slowly upward (so speech doesn't inflate it)
    floor = level < floor ? 0.9 * floor + 0.1 * level : 0.995 * floor + 0.005 * Math.min(level, 0.08);
  }

  function playerRms() {
    playerAnalyser.getByteTimeDomainData(pwave);
    let s = 0;
    for (let i = 0; i < pwave.length; i++) { const v = (pwave[i] - 128) / 128; s += v * v; }
    return Math.sqrt(s / pwave.length);
  }

  // ------------------------------------------------------------------ per-frame processing (~21 ms)
  function onFrame(frame) {
    const now = performance.now();
    const frameMs = (frame.length / ctx.sampleRate) * 1000;
    const level = voiceLevel();
    const pcm = downsample(frame);

    if (recording) {
      recChunks.push(pcm); recSamples += pcm.length;
    } else {
      preroll.push(pcm); prerollSamples += pcm.length;
      const max = (PREROLL_MS / 1000) * TARGET_SR;
      while (prerollSamples - preroll[0].length > max) prerollSamples -= preroll.shift().length;
    }

    if (state === "listening" && vad) return listenTick(now, level, frameMs);
    if (state === "speaking" && barge) return bargeTick(now, level, frameMs);
    if (state === "idle" || state === "thinking") trackFloor(level);
  }

  function listenTick(now, level, frameMs) {
    if (!vad.speech && now - vad.t0 < 300) { vad.cal = Math.min(0.04, Math.max(vad.cal, level)); return; }  // calibrate
    const threshold = Math.max(0.015, (vad.cal || floor) * 2.5);
    if (level > threshold) { vad.speech = true; vad.lastVoice = now; vad.voicedMs += frameMs; }
    else trackFloor(level);
    if (vad.speech && now - vad.lastVoice > SILENCE_MS) finishListening(true);
    else if (!vad.speech && now - vad.t0 > NO_SPEECH_MS) finishListening(false);
    else if (now - vad.t0 > MAX_TURN_MS) finishListening(true);
  }

  function bargeTick(now, level, frameMs) {
    if (!interruptOn()) return;
    const p = playerRms();
    const sinceStart = now - barge.t0;
    if (sinceStart < BARGE_GRACE_MS) {
      // assume the customer is quiet at the start of playback: learn how much agent audio leaks into the mic
      if (p > 0.02) barge.gains.push(level / p);
      return;
    }
    if (barge.gains.length && !barge.learned) {
      const sorted = barge.gains.sort((a, b) => a - b);
      const median = sorted[Math.floor(sorted.length / 2)];
      echoGain = Math.min(1.5, Math.max(0.05, 0.6 * echoGain + 0.4 * median));
      barge.learned = true;
    }
    const cfg = preset();
    const threshold = Math.max(cfg.minLevel, floor * cfg.floorMul, p * echoGain * cfg.echoMul);
    if (level > threshold && flatness() < FLATNESS_MAX) barge.voicedMs += frameMs;
    else {
      barge.voicedMs = Math.max(0, barge.voicedMs - frameMs);   // decay fast: needs *sustained* speech
      if (p < 0.01) trackFloor(level);                           // agent pause: learn the room noise
    }
    if (barge.voicedMs >= cfg.minMs) interruptAgent(true);
  }

  // ------------------------------------------------------------------ reply playback (queue of MP3 chunks)
  function newPlayback() {
    return { items: [], i: 0, active: false, held: false, ended: false, textLen: 0, t0: performance.now(), firstAt: null };
  }

  function pbPush(pb, b64, text) {
    pb.items.push({ b64, text: text || "" });
    if (pb === playback && !pb.active && !pb.held) pbPlayNext(pb);
  }

  function pbPlayNext(pb) {
    if (pb !== playback || pb.held) return;
    if (pb.i >= pb.items.length) {
      pb.active = false;
      if (pb.ended) finishSpeaking(pb);
      return;
    }
    const it = pb.items[pb.i];
    if (!it.b64) { pb.i++; return pbPlayNext(pb); }
    pb.active = true;
    const next = () => { if (pb !== playback || pb.held) return; pb.i++; pbPlayNext(pb); };
    player.onended = next;
    player.onerror = next;
    player.src = `data:audio/mpeg;base64,${it.b64}`;
    if (state !== "speaking") {
      setState("speaking");
      barge = { t0: performance.now(), voicedMs: 0, gains: [], learned: false };
    }
    if (pb.firstAt == null) pb.firstAt = performance.now();
    player.play().catch(next);
  }

  function pbEnd(pb) {
    pb.ended = true;
    if (pb === playback && !pb.active && !pb.held && pb.i >= pb.items.length) finishSpeaking(pb);
  }

  function finishSpeaking(pb) {
    if (pb !== playback) return;
    playback = null;
    barge = null;
    if (state === "speaking" || state === "thinking") {
      if (handsfree.checked && workletNode && sessionId) startListening(); else setState("idle");
    }
  }

  function heardFraction() {
    const pb = playback;
    if (!pb || !pb.items.length) return null;
    let heard = 0;
    for (let k = 0; k < pb.i && k < pb.items.length; k++) heard += pb.items[k].text.length;
    const cur = pb.items[pb.i];
    if (cur && player.duration && isFinite(player.duration)) heard += cur.text.length * (player.currentTime / player.duration);
    const total = Math.max(pb.textLen, pb.items.reduce((a, x) => a + x.text.length, 0)) || 1;
    return Math.min(1, heard / total);
  }

  // ------------------------------------------------------------------ turn control
  function startRecording(withPreroll) {
    recChunks = withPreroll ? preroll.slice() : [];
    recSamples = withPreroll ? prerollSamples : 0;
    preroll = []; prerollSamples = 0;
    recording = true;
  }

  function startListening({ alreadySpeaking = false } = {}) {
    if (!workletNode) return;
    const now = performance.now();
    startRecording(alreadySpeaking);
    vad = { t0: now, cal: alreadySpeaking ? floor : 0, speech: alreadySpeaking, lastVoice: now, voicedMs: 0 };
    setState("listening", alreadySpeaking ? "Go ahead, I'm listening…" : undefined);
    hintEl.textContent = "I'll send when you pause. Tap to send now.";
  }

  function interruptAgent(byVoice) {
    pendingInterrupt = { heard: heardFraction(), at: player.currentTime, byVoice, voicedMs: barge ? barge.voicedMs : 0 };
    player.pause();
    if (playback) playback.held = true;
    barge = null;
    startListening({ alreadySpeaking: byVoice });
  }

  function resumeAgent() {
    const at = pendingInterrupt ? pendingInterrupt.at : 0;
    pendingInterrupt = null;
    const pb = playback;
    if (!pb) { setState("idle"); return; }
    pb.held = false;
    setState("speaking");
    barge = { t0: performance.now(), voicedMs: 0, gains: [], learned: true };
    hintEl.textContent = "That sounded like background noise, so I carried on.";
    if (pb.active) {
      try { player.currentTime = Math.max(0, at - 0.3); } catch { /* keep position */ }
      player.play().catch(() => { pb.i++; pbPlayNext(pb); });
    } else {
      pbPlayNext(pb);
    }
  }

  function dropPlayback() {
    player.pause();
    playback = null;
    barge = null;
  }

  function finishListening(send) {
    if (!recording) return;
    recording = false;
    const hadSpeech = vad && vad.speech;
    const voicedMs = vad ? vad.voicedMs : 0;
    vad = null;
    // Voice interrupt that turns out to be a short blip (cough, door, TV burst): resume the agent instead.
    if (pendingInterrupt && pendingInterrupt.byVoice && pendingInterrupt.voicedMs + voicedMs < preset().falseMs + preset().minMs) {
      recChunks = []; recSamples = 0;
      return resumeAgent();
    }
    const samples = recSamples;
    const chunks = recChunks;
    recChunks = []; recSamples = 0;
    if (!send || !hadSpeech || samples < TARGET_SR * 0.3) {
      pendingInterrupt = null;
      dropPlayback();
      setState("idle");
      hintEl.textContent = "Didn't catch that. Tap the mic and try again.";
      return;
    }
    const wav = encodeWav(chunks, samples);
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("voice", voiceSel.value);
    form.append("audio", wav, "speech.wav");
    form.append("turn_id", newTurnId());
    for (const [k, v] of Object.entries(modelPrefs())) if (v) form.append(k, v);
    if (preferredLang && preferredLang !== "en-IN") form.append("language", preferredLang);
    if (pendingInterrupt) {
      form.append("interrupted", "true");
      if (pendingInterrupt.heard != null) form.append("heard_fraction", pendingInterrupt.heard.toFixed(2));
    }
    const wasInterrupt = !!pendingInterrupt;
    pendingInterrupt = null;
    runTurn((signal) => fetch("/api/turn", { method: "POST", body: form, signal }), { wasInterrupt });
  }

  function encodeWav(chunks, n) {
    const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, TARGET_SR, true); v.setUint32(28, TARGET_SR * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, "data"); v.setUint32(40, n * 2, true);
    let o = 44;
    for (const c of chunks) for (let i = 0; i < c.length; i++, o += 2) {
      const s = Math.max(-1, Math.min(1, c[i]));
      v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  const newTurnId = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random());
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  class ServerError extends Error {}

  // One streamed turn. The server sends NDJSON events: transcript, reply_start, text (deltas), audio (chunks),
  // retract (safety check flagged the reply), done, error, empty. On a dropped connection the same turn_id is
  // re-requested and the server replays its events; already-handled events are skipped.
  async function runTurn(doFetch, { wasInterrupt = false } = {}) {
    const turn = ++turnSeq;
    currentAbort?.abort();
    dropPlayback();
    const pb = playback = newPlayback();
    const live = () => turn === turnSeq;
    setState("thinking");
    hintEl.textContent = "";
    showTyping();

    let row = null, text = "", seen = 0;
    const handle = (ev) => {
      switch (ev.type) {
        case "transcript":
          hideTyping();
          addRow("user", ev.transcript, { tags: [wasInterrupt ? "interrupted" : ""] });
          showTyping();
          break;
        case "empty":
          hideTyping();
          playback = null;
          setState("idle");
          hintEl.textContent = "I couldn't hear anything. Tap the mic and try again.";
          if (handsfree.checked) startListening();
          return "stop";
        case "reply_start":
          hideTyping();
          if (!row) { row = addRow("agent", ""); row.querySelector(".msg").classList.add("streaming"); }
          if (ev.language) setLanguage(ev.language);
          break;
        case "text":
          if (!row) { hideTyping(); row = addRow("agent", ""); row.querySelector(".msg").classList.add("streaming"); }
          text += ev.text;
          pb.textLen = text.length;
          row.querySelector(".body").textContent = text;
          scrollDown();
          break;
        case "audio":
          pbPush(pb, ev.audio, ev.text);
          break;
        case "retract":
          player.pause();
          pb.items = []; pb.i = 0; pb.active = false;
          text = "";
          if (row) { row.querySelector(".body").textContent = ""; row.classList.add("blocked"); }
          break;
        case "done": {
          hideTyping();
          if (!row) row = addRow("agent", "");
          row.querySelector(".msg").classList.remove("streaming");
          row.querySelector(".body").textContent = ev.reply;
          if (ev.guardrail_blocked) row.classList.add("blocked");
          setLanguage(ev.reply_language);
          const t = ev.timings || {};
          // time from the end of the customer's turn to the first audio of the reply
          const firstMs = pb.firstAt ? pb.firstAt - pb.t0 : t.first_audio_ms;
          setTags(row, [TONE_LABEL[ev.tone] || ev.tone,
            ev.guardrail_blocked ? "safety check" : "",
            { text: `${(firstMs / 1000).toFixed(1)} s`, title: "Time from the end of your turn to the reply's first audio" }]);
          showLatency(firstMs, t);
          break;
        }
        case "error":
          throw new ServerError(ev.detail || "server error");
      }
    };

    try {
      for (let attempt = 0; ; attempt++) {
        const ctl = new AbortController();
        currentAbort = ctl;
        let idle = setTimeout(() => ctl.abort(), IDLE_TIMEOUT_MS);
        const bump = () => { clearTimeout(idle); idle = setTimeout(() => ctl.abort(), IDLE_TIMEOUT_MS); };
        try {
          const res = await doFetch(ctl.signal);
          if (!res.ok) {
            if ([502, 503, 504].includes(res.status) && attempt < RETRY_DELAYS.length) throw new Error(`HTTP ${res.status}`);
            throw new ServerError((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
          }
          const reader = res.body.getReader();
          const dec = new TextDecoder();
          let buf = "", idx = 0, stop = false;
          while (!stop) {
            const { value, done } = await reader.read();
            if (done) break;
            bump();
            buf += dec.decode(value, { stream: true });
            let nl;
            while ((nl = buf.indexOf("\n")) >= 0) {
              const line = buf.slice(0, nl).trim();
              buf = buf.slice(nl + 1);
              if (!line) continue;
              if (idx++ < seen) continue;          // replayed after a retry
              seen++;
              if (!live()) { ctl.abort(); return; }
              if (handle(JSON.parse(line)) === "stop") { stop = true; break; }
            }
          }
          clearTimeout(idle);
          if (!live()) return;
          if (stop) return;
          if (!seen || !text && !pb.items.length && !row) throw new Error("empty response");
          break;
        } catch (err) {
          clearTimeout(idle);
          if (!live()) return;
          if (err instanceof ServerError || attempt >= RETRY_DELAYS.length) throw err;
          statusEl.textContent = "Connection hiccup, retrying…";
          await sleep(RETRY_DELAYS[attempt]);
          if (!live()) return;
        }
      }
      pbEnd(pb);
    } catch (err) {
      if (!live()) return;
      hideTyping();
      playback = null;
      const msg = err instanceof ServerError ? err.message
        : err.name === "AbortError" ? "the server took too long to answer" : "couldn't reach the server";
      addNote(`Something went wrong: ${msg}. Tap the mic and say that again.`);
      setState("idle");
    }
  }

  async function startSession({ speakGreeting = true } = {}) {
    setState("starting");
    const res = await fetch("/api/session", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice: voiceSel.value, ...modelPrefs() }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `could not start a session (HTTP ${res.status})`);
    const data = await res.json();
    sessionId = data.session_id;
    agentName = data.agent_name || agentName;
    preferredLang = null;
    startTimer();
    const row = addRow("agent", data.reply);
    setTags(row, [{ text: "AI disclosure", title: "Every call starts by saying this is an AI assistant" }]);
    if (!speakGreeting || !data.audio) { setState("idle"); return; }
    ++turnSeq;
    const pb = playback = newPlayback();
    pbPush(pb, data.audio, data.reply);
    pbEnd(pb);
  }

  // Ending a call triggers its sales evaluation on the server. Fire-and-forget: nothing waits on it.
  function notifyEnd(id) {
    if (!id) return;
    const body = JSON.stringify({ session_id: id });
    try {
      fetch("/api/session/end", { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: true }).catch(() => {});
    } catch { /* ignore */ }
  }
  window.addEventListener("pagehide", () => {
    if (sessionId) navigator.sendBeacon("/api/session/end", new Blob([JSON.stringify({ session_id: sessionId })], { type: "application/json" }));
  });

  function resetCall(message) {
    notifyEnd(sessionId);
    ++turnSeq;
    currentAbort?.abort();
    dropPlayback();
    if (recording) { recording = false; recChunks = []; recSamples = 0; }
    vad = null; pendingInterrupt = null; sessionId = null; preferredLang = null;
    clearInterval(timerId);
    timerEl.hidden = true; endCallBtn.hidden = true; langChip.hidden = true; latencyEl.hidden = true;
    logEl.innerHTML = "";
    emptyEl.hidden = false;
    hintEl.textContent = "";
    setState("idle", message);
  }

  async function sendText(text) {
    if (!text || state === "thinking" || state === "starting") return;
    try {
      ensureContext();
      if (ctx.state === "suspended") await ctx.resume();
      let interrupted = false, heard = null;
      if (state === "speaking") { interrupted = true; heard = heardFraction(); }
      dropPlayback();
      if (recording) { recording = false; vad = null; recChunks = []; recSamples = 0; }
      if (!sessionId) await startSession({ speakGreeting: false });
      addRow("user", text, { tags: [interrupted ? "interrupted" : ""] });
      const turnId = newTurnId();
      await runTurn((signal) => fetch("/api/text", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal,
        body: JSON.stringify({ session_id: sessionId, text, voice: voiceSel.value, interrupted, heard_fraction: heard,
                               turn_id: turnId, language: preferredLang || "en-IN", llm: modelPrefs().llm,
                               tts: modelPrefs().tts }),
      }));
    } catch (err) {
      setState("idle");
      addNote(`Error: ${err.message}`);
    }
  }

  // ------------------------------------------------------------------ events
  micBtn.addEventListener("click", async () => {
    try {
      if (state === "thinking" || state === "starting") return;
      if (state === "listening") return finishListening(true);
      await ensureMic();
      if (state === "speaking") return interruptAgent(false);
      if (!sessionId) return await startSession();
      startListening();
    } catch (err) {
      setState("idle");
      const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
      addNote(denied ? "Microphone permission is needed to talk. You can also type below." : `Error: ${err.message}`);
    }
  });

  $("textForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("textInput");
    const text = input.value.trim();
    if (!text || state === "thinking" || state === "starting") return;
    input.value = "";
    sendText(text);
  });

  for (const pill of document.querySelectorAll(".pill[data-text]")) {
    pill.addEventListener("click", () => sendText(pill.dataset.text));
  }

  endCallBtn.addEventListener("click", () => resetCall("Call ended. Tap the mic to start a new call."));

  settingsBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = settingsEl.hidden;
    settingsEl.hidden = !open;
    settingsBtn.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (e) => {
    if (!settingsEl.hidden && !settingsEl.contains(e.target)) { settingsEl.hidden = true; settingsBtn.setAttribute("aria-expanded", "false"); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !settingsEl.hidden) { settingsEl.hidden = true; settingsBtn.setAttribute("aria-expanded", "false"); settingsBtn.focus(); }
  });

  interruptSel.value = localStorage.getItem("interrupt") || "medium";
  interruptSel.addEventListener("change", () => {
    localStorage.setItem("interrupt", interruptSel.value);
    if (state === "speaking") setState("speaking");
  });
  handsfree.checked = localStorage.getItem("handsfree") !== "0";
  handsfree.addEventListener("change", () => localStorage.setItem("handsfree", handsfree.checked ? "1" : "0"));

  function applyAgent() {
    agentName = voiceSel.selectedOptions[0]?.dataset.name || agentName;
    avatarEl.textContent = agentName[0];
    agentNameEl.textContent = agentName;
  }

  voiceSel.addEventListener("change", () => {
    localStorage.setItem("voice", voiceSel.value);
    applyAgent();
    if (sessionId) resetCall(`Voice changed to ${agentName}. Tap the mic to start a new call.`);
    else setState(state);
  });

  async function loadVoices() {
    try {
      const { default: def, voices } = await (await fetch("/api/voices")).json();
      const saved = localStorage.getItem("voice");
      voiceSel.innerHTML = "";
      for (const v of voices) {
        const o = document.createElement("option");
        o.value = v.id; o.textContent = v.label; o.dataset.name = v.name;
        voiceSel.appendChild(o);
      }
      voiceSel.value = voices.some((v) => v.id === saved) ? saved : def;
      applyAgent();
      if (state === "idle") setState("idle");
    } catch { /* keep defaults */ }
  }
  loadVoices();

  async function loadModels() {
    try {
      const opts = await (await fetch("/api/models")).json();
      for (const [kind, el] of Object.entries(modelSels)) {
        const { default: def, options } = opts[kind];
        el.replaceChildren(...options.map((o) => {
          const opt = document.createElement("option");
          opt.value = o.id; opt.textContent = o.id === def ? `${o.label} (default)` : o.label;
          return opt;
        }));
        const saved = localStorage.getItem(`model_${kind}`);
        el.value = options.some((o) => o.id === saved) ? saved : def;
      }
    } catch { /* server picks its defaults */ }
  }
  for (const [kind, el] of Object.entries(modelSels)) {
    el.addEventListener("change", () => localStorage.setItem(`model_${kind}`, el.value));
  }
  loadModels();

  // ------------------------------------------------------------------ visualizer
  function resize() {
    const dpr = window.devicePixelRatio || 1, r = canvas.getBoundingClientRect();
    canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  }
  window.addEventListener("resize", resize);
  resize();

  const BARS = 72;
  const smooth = new Float32Array(BARS);

  function draw(now) {
    requestAnimationFrame(draw);
    const w = canvas.width, h = canvas.height, cx = w / 2, cy = h / 2;
    const base = w * 0.235, maxLen = w * 0.22;
    g.clearRect(0, 0, w, h);

    let analyser = null, color = "0, 76, 143";
    if (state === "listening" && micAnalyser) { analyser = micAnalyser; color = "226, 35, 42"; }
    else if (state === "speaking" && playerAnalyser) { analyser = playerAnalyser; color = "31, 111, 209"; }

    let level = 0;
    if (analyser) {
      analyser.getByteFrequencyData(freq);
      const usable = Math.floor(analyser.frequencyBinCount * 0.7);
      for (let i = 0; i < BARS; i++) {
        const k = i < BARS / 2 ? i : BARS - 1 - i;            // mirrored ring
        const bin = Math.min(usable - 1, Math.floor((k / (BARS / 2)) * usable));
        const v = freq[bin] / 255;
        smooth[i] += (v - smooth[i]) * 0.35;
        level += smooth[i];
      }
      level /= BARS;
    } else {
      const t = now / 1000;
      for (let i = 0; i < BARS; i++) {
        const idle = state === "thinking" ? 0.12 + 0.1 * Math.sin(t * 6 - i * 0.35) : 0.04 + 0.03 * Math.sin(t * 1.6 + i * 0.5);
        smooth[i] += (Math.max(0, idle) - smooth[i]) * 0.1;
      }
    }
    micBtn.style.setProperty("--level", Math.min(1, level * 2.5).toFixed(3));

    for (let r = 0; r < 3; r++) {
      g.beginPath();
      g.arc(cx, cy, base + (r + 1) * w * 0.035 + level * w * 0.06, 0, Math.PI * 2);
      g.strokeStyle = `rgba(${color}, ${0.10 - r * 0.03 + level * 0.15})`;
      g.lineWidth = w * 0.006;
      g.stroke();
    }
    g.lineCap = "round";
    g.lineWidth = Math.max(2, w * 0.009);
    for (let i = 0; i < BARS; i++) {
      const a = (i / BARS) * Math.PI * 2 - Math.PI / 2;
      const len = 4 + smooth[i] * maxLen;
      const x1 = cx + Math.cos(a) * (base + 6), y1 = cy + Math.sin(a) * (base + 6);
      const x2 = cx + Math.cos(a) * (base + 6 + len), y2 = cy + Math.sin(a) * (base + 6 + len);
      g.strokeStyle = `rgba(${color}, ${0.35 + smooth[i] * 0.65})`;
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
    }
  }
  requestAnimationFrame(draw);

  setState("idle");
  if (!navigator.mediaDevices || !window.AudioWorkletNode) {
    hintEl.textContent = "Voice needs Chrome, Edge, Safari or Firefox over HTTPS (or localhost). You can type below.";
  }
})();
