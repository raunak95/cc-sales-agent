// Voice UI: mic capture with silence detection, radial audio visualizer, turn-taking with the agent.
(() => {
  const $ = (id) => document.getElementById(id);
  const micBtn = $("mic"), wrap = $("micWrap"), statusEl = $("status"), hintEl = $("hint");
  const logEl = $("log"), player = $("player"), handsfree = $("handsfree");
  const canvas = $("viz"), g = canvas.getContext("2d");

  // Silence detection tuning
  const SILENCE_MS = 1100;      // stop after this much silence once speech started
  const NO_SPEECH_MS = 9000;    // give up if nobody speaks
  const MAX_TURN_MS = 25000;    // Sarvam REST STT accepts < 30 s

  let state = "idle";           // idle | starting | listening | thinking | speaking
  let sessionId = null;
  let ctx, stream, micAnalyser, playerAnalyser, recorder, chunks = [];
  let vad = null;
  const freq = new Uint8Array(128), wave = new Uint8Array(1024);

  function setState(s, text) {
    state = s;
    wrap.classList.remove("listening", "thinking", "speaking");
    if (s !== "idle" && s !== "starting") wrap.classList.add(s);
    statusEl.textContent = text ?? {
      idle: "Tap the mic to talk to Priya",
      starting: "Connecting…",
      listening: "Listening… speak now",
      thinking: "Thinking…",
      speaking: "Priya is speaking — tap to interrupt",
    }[s];
    micBtn.setAttribute("aria-label", s === "listening" ? "Stop and send" : "Start talking");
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
  }

  async function ensureAudio() {
    if (!ctx) {
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      playerAnalyser = ctx.createAnalyser();
      playerAnalyser.fftSize = 256;
      const src = ctx.createMediaElementSource(player);
      src.connect(playerAnalyser);
      playerAnalyser.connect(ctx.destination);
    }
    if (ctx.state === "suspended") await ctx.resume();
    if (!stream) {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      micAnalyser = ctx.createAnalyser();
      micAnalyser.fftSize = 2048;
      micAnalyser.smoothingTimeConstant = 0.6;
      ctx.createMediaStreamSource(stream).connect(micAnalyser);
    }
  }

  function pickMime() {
    const types = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
    return types.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
  }

  function rms() {
    micAnalyser.getByteTimeDomainData(wave);
    let sum = 0;
    for (let i = 0; i < wave.length; i++) { const v = (wave[i] - 128) / 128; sum += v * v; }
    return Math.sqrt(sum / wave.length);
  }

  function startListening() {
    if (!stream) return;
    player.pause();
    chunks = [];
    const mime = pickMime();
    recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = onRecorderStop;
    recorder.start(250);
    const t0 = performance.now();
    vad = { t0, floor: 0.01, samples: 0, speech: false, lastVoice: t0, send: true };
    setState("listening");
    hintEl.textContent = "I'll send automatically when you pause. Tap to send now.";
  }

  function stopListening(send = true) {
    if (!recorder || recorder.state === "inactive") return;
    vad.send = send;
    recorder.stop();
  }

  function vadTick(now) {
    if (state !== "listening" || !vad) return;
    const level = rms();
    if (now - vad.t0 < 350) {               // calibrate background noise
      vad.floor = Math.max(vad.floor, level);
      return;
    }
    const threshold = Math.max(0.02, vad.floor * 2.2);
    if (level > threshold) { vad.speech = true; vad.lastVoice = now; }
    if (vad.speech && now - vad.lastVoice > SILENCE_MS) stopListening(true);
    else if (!vad.speech && now - vad.t0 > NO_SPEECH_MS) stopListening(false);
    else if (now - vad.t0 > MAX_TURN_MS) stopListening(true);
  }

  async function onRecorderStop() {
    const send = vad && vad.send && vad.speech;
    const type = recorder.mimeType || "audio/webm";
    const blob = new Blob(chunks, { type });
    vad = null;
    if (!send || blob.size < 1500) {
      setState("idle");
      hintEl.textContent = "Didn't catch that. Tap the mic and try again.";
      return;
    }
    const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("audio", blob, `speech.${ext}`);
    await runTurn(() => fetch("/api/turn", { method: "POST", body: form }));
  }

  async function runTurn(doFetch) {
    setState("thinking");
    hintEl.textContent = "";
    try {
      const res = await doFetch();
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      const data = await res.json();
      if (data.empty) {
        setState("idle");
        hintEl.textContent = "I couldn't hear anything. Tap the mic and try again.";
        if (handsfree.checked) startListening();
        return;
      }
      if (data.transcript) addMsg("user", data.transcript, data.language && data.language !== "en-IN" ? data.language : "");
      const t = data.timings || {};
      addMsg("agent", data.reply, t.agent_ms != null ? `stt ${t.stt_ms}ms · agent ${t.agent_ms}ms · tts ${t.tts_ms}ms` : "",
             data.guardrail_blocked ? "blocked" : "");
      await speak(data.audio, data.audio_mime);
    } catch (err) {
      addMsg("err", `Something went wrong: ${err.message}`, "", "err");
      setState("idle");
    }
  }

  function speak(b64, mime = "audio/mpeg") {
    return new Promise((resolve) => {
      const after = () => {
        if (state !== "speaking") return resolve();
        if (handsfree.checked) startListening(); else setState("idle");
        resolve();
      };
      if (!b64) { setState("idle"); return after(); }
      player.src = `data:${mime};base64,${b64}`;
      setState("speaking");
      player.onended = after;
      player.onerror = after;
      player.play().catch(after);
    });
  }

  async function startSession() {
    setState("starting");
    const res = await fetch("/api/session", { method: "POST" });
    if (!res.ok) throw new Error("could not start a session");
    const data = await res.json();
    sessionId = data.session_id;
    addMsg("agent", data.reply);
    await speak(data.audio, data.audio_mime);
  }

  micBtn.addEventListener("click", async () => {
    try {
      if (state === "thinking" || state === "starting") return;
      if (state === "listening") return stopListening(true);
      await ensureAudio();
      if (state === "speaking") { player.pause(); return startListening(); }   // barge-in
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
    if (!text || state === "thinking") return;
    input.value = "";
    try {
      if (ctx && ctx.state === "suspended") await ctx.resume();
      if (!ctx) { // set up playback analyser without requiring the mic
        ctx = new (window.AudioContext || window.webkitAudioContext)();
        playerAnalyser = ctx.createAnalyser(); playerAnalyser.fftSize = 256;
        const src = ctx.createMediaElementSource(player); src.connect(playerAnalyser); playerAnalyser.connect(ctx.destination);
      }
      if (state === "listening") stopListening(false);
      player.pause();
      if (!sessionId) {
        const r = await fetch("/api/session", { method: "POST" });
        const d = await r.json(); sessionId = d.session_id; addMsg("agent", d.reply);
      }
      addMsg("user", text);
      await runTurn(async () => {
        const r = await fetch("/api/text", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId, text }),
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

  // ---------------------------------------------------------------- visualizer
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
    vadTick(now);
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
        // mirror so the ring is symmetric left/right
        const k = i < BARS / 2 ? i : BARS - 1 - i;
        const bin = Math.min(usable - 1, Math.floor((k / (BARS / 2)) * usable));
        const v = (analyser === micAnalyser ? freq[Math.min(bin, freq.length - 1)] : freq[bin]) / 255;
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

    // soft glow rings
    for (let r = 0; r < 3; r++) {
      g.beginPath();
      g.arc(cx, cy, base + (r + 1) * w * 0.035 + level * w * 0.06, 0, Math.PI * 2);
      g.strokeStyle = `rgba(${color}, ${0.10 - r * 0.03 + level * 0.15})`;
      g.lineWidth = w * 0.006;
      g.stroke();
    }

    // radial bars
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

  if (!navigator.mediaDevices || !window.MediaRecorder) {
    hintEl.textContent = "Your browser doesn't support voice recording here. Please use Chrome, Edge or Safari over HTTPS, or type below.";
  }
})();
