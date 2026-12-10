// Voice UI: raw mic capture (AudioWorklet) -> 16 kHz WAV, silence endpointing, voice barge-in, radial visualizer.
(() => {
  const $ = (id) => document.getElementById(id);
  const micBtn = $("mic"), wrap = $("micWrap"), statusEl = $("status"), hintEl = $("hint");
  const logEl = $("log"), player = $("player"), handsfree = $("handsfree"), interruptSel = $("interrupt");
  const voiceSel = $("voice");
  const canvas = $("viz"), g = canvas.getContext("2d");

  // ---- tuning ----
  const TARGET_SR = 16000;          // Sarvam STT works best at 16 kHz
  const SILENCE_MS = 1000;          // end of turn after this much silence
  const NO_SPEECH_MS = 9000;        // give up listening if nobody speaks
  const MAX_TURN_MS = 25000;        // Sarvam REST STT accepts < 30 s
  const PREROLL_MS = 800;           // audio kept from before barge-in detection
  const BARGE_GRACE_MS = 450;       // ignore the first part of playback (used to measure echo)
  const FLATNESS_MAX = 0.5;         // speech has a peaky spectrum; steady noise (fan, traffic, hiss) is flat
  const FETCH_TIMEOUT_MS = 45000;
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
  let pendingInterrupt = null;      // {heard, at, voicedMs} attached to the next request
  let ds = null;                    // downsampler state
  const freq = new Uint8Array(128), pwave = new Uint8Array(256);

  // ------------------------------------------------------------------ UI helpers
  const statusText = (s) => ({
    idle: `Tap the mic to talk to ${agentName}`,
    starting: "Connecting…",
    listening: "Listening… speak now",
    thinking: "Thinking…",
    speaking: interruptOn() ? `${agentName} is speaking — just talk to interrupt` : `${agentName} is speaking — tap to interrupt`,
  }[s]);

  function setState(s, text) {
    state = s;
    wrap.classList.remove("listening", "thinking", "speaking");
    if (s !== "idle" && s !== "starting") wrap.classList.add(s);
    statusEl.textContent = text ?? statusText(s);
    micBtn.setAttribute("aria-label", s === "listening" ? "Stop and send" : s === "speaking" ? "Interrupt" : "Start talking");
  }

  function addMsg(role, text, meta, extra = "") {
    const div = document.createElement("div");
    div.className = `msg ${role} ${extra}`.trim();
    div.textContent = text;
    if (meta) {
      const m = document.createElement("span");
      m.className = "meta";
      m.textContent = meta;
      div.appendChild(m);
    }
    logEl.appendChild(div);
    logEl.scrollTop = logEl.scrollHeight;
    return div;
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
    hintEl.textContent = "I'll send automatically when you pause. Tap to send now.";
  }

  function interruptAgent(byVoice) {
    const heard = player.duration && isFinite(player.duration) ? player.currentTime / player.duration : null;
    pendingInterrupt = { heard, at: player.currentTime, byVoice, voicedMs: barge ? barge.voicedMs : 0 };
    player.pause();
    barge = null;
    startListening({ alreadySpeaking: byVoice });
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
    if (preferredLang && preferredLang !== "en-IN") form.append("language", preferredLang);
    if (pendingInterrupt) {
      form.append("interrupted", "true");
      if (pendingInterrupt.heard != null) form.append("heard_fraction", pendingInterrupt.heard.toFixed(2));
    }
    const wasInterrupt = !!pendingInterrupt;
    pendingInterrupt = null;
    runTurn((signal) => fetch("/api/turn", { method: "POST", body: form, signal }), wasInterrupt);
  }

  function resumeAgent() {
    const at = pendingInterrupt ? pendingInterrupt.at : 0;
    pendingInterrupt = null;
    setState("speaking", `${agentName} is speaking`);
    barge = { t0: performance.now(), voicedMs: 0, gains: [], learned: true };
    try { player.currentTime = Math.max(0, at - 0.3); } catch { /* keep position */ }
    player.play().catch(() => setState("idle"));
    hintEl.textContent = "That sounded like background noise, so I carried on.";
  }

  const newTurnId = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random());

  // fetch with a timeout and automatic retries on network errors / gateway errors (same turn_id => no double turn)
  async function fetchWithRetry(doFetch) {
    for (let attempt = 0; ; attempt++) {
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), FETCH_TIMEOUT_MS);
      try {
        const res = await doFetch(ctl.signal);
        clearTimeout(timer);
        if ([502, 503, 504].includes(res.status) && attempt < RETRY_DELAYS.length) throw new Error(`HTTP ${res.status}`);
        return res;
      } catch (err) {
        clearTimeout(timer);
        if (attempt >= RETRY_DELAYS.length) {
          throw new Error(err.name === "AbortError" ? "the server took too long to answer" : "couldn't reach the server");
        }
        statusEl.textContent = "Connection hiccup, retrying…";
        await new Promise((r) => setTimeout(r, RETRY_DELAYS[attempt]));
      }
    }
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

  async function runTurn(doFetch, wasInterrupt = false) {
    setState("thinking");
    hintEl.textContent = "";
    try {
      const res = await fetchWithRetry(doFetch);
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
      const data = await res.json();
      if (data.empty) {
        setState("idle");
        hintEl.textContent = "I couldn't hear anything. Tap the mic and try again.";
        if (handsfree.checked) startListening();
        return;
      }
      if (data.transcript) {
        const meta = [wasInterrupt ? "interrupted" : "", data.language && data.language !== "en-IN" ? data.language : ""].filter(Boolean).join(" · ");
        addMsg("user", data.transcript, meta);
      }
      const t = data.timings || {};
      const meta = [data.tone, t.agent_ms != null ? `stt ${t.stt_ms}ms · agent ${t.agent_ms}ms · tts ${t.tts_ms}ms` : ""].filter(Boolean).join(" · ");
      addMsg("agent", data.reply, meta, data.guardrail_blocked ? "blocked" : "");
      if (data.reply_language) preferredLang = data.reply_language;
      await speak(data.audio, data.audio_mime);
    } catch (err) {
      addMsg("err", `Something went wrong: ${err.message}. Tap the mic and say that again.`, "", "err");
      setState("idle");
    }
  }

  function speak(b64, mime = "audio/mpeg") {
    return new Promise((resolve) => {
      if (!b64) { setState("idle"); return resolve(); }
      const done = () => {
        player.onended = player.onerror = null;
        if (state !== "speaking") return resolve();       // interrupted: listening already started
        barge = null;
        if (handsfree.checked && workletNode) startListening(); else setState("idle");
        resolve();
      };
      player.src = `data:${mime};base64,${b64}`;
      player.onended = done;
      player.onerror = done;
      setState("speaking");
      barge = { t0: performance.now(), voicedMs: 0, gains: [], learned: false };
      player.play().catch(done);
    });
  }

  async function startSession() {
    setState("starting");
    const res = await fetch("/api/session", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice: voiceSel.value }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `could not start a session (HTTP ${res.status})`);
    const data = await res.json();
    sessionId = data.session_id;
    agentName = data.agent_name || agentName;
    preferredLang = null;
    addMsg("agent", data.reply, "AI disclosure · " + (data.tone || "warm"));
    await speak(data.audio, data.audio_mime);
  }

  function resetCall(message) {
    player.pause();
    if (recording) { recording = false; recChunks = []; recSamples = 0; }
    vad = null; barge = null; pendingInterrupt = null; sessionId = null; preferredLang = null;
    logEl.innerHTML = "";
    setState("idle", message);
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
      addMsg("err", denied ? "Microphone permission is needed to talk. You can also type below." : `Error: ${err.message}`, "", "err");
    }
  });

  $("textForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("textInput");
    const text = input.value.trim();
    if (!text || state === "thinking" || state === "starting") return;
    input.value = "";
    try {
      ensureContext();
      if (ctx.state === "suspended") await ctx.resume();
      let interrupted = false, heard = null;
      if (state === "speaking") {
        interrupted = true;
        heard = player.duration && isFinite(player.duration) ? player.currentTime / player.duration : null;
      }
      player.pause(); barge = null;
      if (recording) { recording = false; vad = null; recChunks = []; recSamples = 0; }
      if (!sessionId) {
        const r = await fetch("/api/session", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ voice: voiceSel.value }),
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || `could not start a session (HTTP ${r.status})`);
        sessionId = d.session_id; agentName = d.agent_name || agentName;
        addMsg("agent", d.reply, "AI disclosure");
      }
      addMsg("user", text, interrupted ? "interrupted" : "");
      const turnId = newTurnId();
      await runTurn(async (signal) => {
        const r = await fetch("/api/text", {
          method: "POST", headers: { "Content-Type": "application/json" }, signal,
          body: JSON.stringify({ session_id: sessionId, text, voice: voiceSel.value, interrupted, heard_fraction: heard,
                                 turn_id: turnId, language: preferredLang || "en-IN" }),
        });
        if (!r.ok) return r;
        const d = await r.json();
        d.transcript = "";                       // already shown
        return new Response(JSON.stringify(d), { status: 200 });
      });
    } catch (err) {
      addMsg("err", `Error: ${err.message}`, "", "err");
    }
  });

  interruptSel.value = localStorage.getItem("interrupt") || "medium";
  interruptSel.addEventListener("change", () => {
    localStorage.setItem("interrupt", interruptSel.value);
    if (state === "speaking") setState("speaking");
  });

  voiceSel.addEventListener("change", () => {
    localStorage.setItem("voice", voiceSel.value);
    agentName = voiceSel.selectedOptions[0].dataset.name || agentName;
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
      agentName = voiceSel.selectedOptions[0].dataset.name;
      if (state === "idle") setState("idle");
    } catch { /* keep defaults */ }
  }
  loadVoices();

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

  if (!navigator.mediaDevices || !window.AudioWorkletNode) {
    hintEl.textContent = "Voice needs Chrome, Edge, Safari or Firefox over HTTPS (or localhost). You can type below.";
  }
})();
