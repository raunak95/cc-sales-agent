// Voice UI over LiveKit (WebRTC). The browser only joins a room and publishes the mic, with the browser's echo
// cancellation, noise suppression and auto gain. The voice worker (app/voice_worker.py) handles turn detection,
// interruptions, the agent and the voice. Live transcripts arrive on the "lk.transcription" text streams, and
// the agent's state (listening / thinking / speaking) is a participant attribute.
// LiveKit is required: without it the page says so instead of offering a call.
(async () => {
  let health = null;
  try { health = await (await fetch("/api/health")).json(); } catch { /* reported below */ }
  if (!health || !health.livekit || !window.LivekitClient) {
    const why = !health ? "The server can't be reached right now. Try again in a minute."
      : !health.livekit ? "Voice calls aren't set up on this server yet (LiveKit isn't configured)."
      : "The voice library didn't load. Check your connection and reload the page.";
    document.getElementById("status").textContent = "Calls unavailable";
    document.getElementById("hint").textContent = why;
    for (const id of ["mic", "textInput"]) { const el = document.getElementById(id); if (el) el.disabled = true; }
    const send = document.querySelector("#textForm button"); if (send) send.disabled = true;
    document.querySelectorAll(".suggest .pill").forEach((b) => { b.disabled = true; });
    const sug = document.querySelector(".suggest"); if (sug) sug.hidden = true;
    return;
  }

  const LK = window.LivekitClient;
  const $ = (id) => document.getElementById(id);
  const micBtn = $("mic"), wrap = $("micWrap"), statusEl = $("status"), hintEl = $("hint");
  const logEl = $("log"), convoBody = $("convoBody"), emptyEl = $("empty");
  const pauseSel = $("pause"), voiceSel = $("voice");
  const modelSels = { stt: $("sttModel"), llm: $("llmModel"), tts: $("ttsModel") };
  const modelPrefs = () => Object.fromEntries(Object.entries(modelSels).map(([k, el]) => [k, el.value || null]));
  const langChip = $("langChip"), timerEl = $("timer"), endCallBtn = $("endCall"), latencyEl = $("latency");
  const settingsBtn = $("settingsBtn"), settingsEl = $("settings"), avatarEl = $("avatar"), agentNameEl = $("agentName");
  const canvas = $("viz"), g = canvas.getContext("2d");

  const LANG_NAMES = {
    "en-IN": "English", "hi-IN": "हिंदी", "bn-IN": "বাংলা", "gu-IN": "ગુજરાતી", "kn-IN": "ಕನ್ನಡ", "ml-IN": "മലയാളം",
    "mr-IN": "मराठी", "od-IN": "ଓଡ଼ିଆ", "pa-IN": "ਪੰਜਾਬੀ", "ta-IN": "தமிழ்", "te-IN": "తెలుగు",
  };

  let state = "idle";               // idle | starting | listening | thinking | speaking
  let room = null, sessionId = null, agentName = "Simran", agentIdentity = null;
  let muted = false, callStart = 0, timerId = null, userStoppedAt = 0, typedAt = false;
  let audioCtx = null, micAnalyser = null, agentAnalyser = null;
  const segments = new Map();       // transcript segment id -> row
  let agentJoined = null, markAgentJoined = () => {};   // resolves once the agent is in the room
  const freq = new Uint8Array(128);

  // ------------------------------------------------------------------ UI helpers
  const statusText = (s) => ({
    idle: `Tap the mic to talk to ${agentName}`,
    starting: "Connecting…",
    listening: muted ? "Muted. Tap the mic to unmute" : "Listening…",
    thinking: "Thinking…",
    speaking: `${agentName} is speaking. Talk or tap the mic to interrupt`,
  }[s]);

  function setState(s, text) {
    state = s;
    document.body.dataset.state = s;
    wrap.classList.remove("listening", "thinking", "speaking");
    if (s !== "idle" && s !== "starting") wrap.classList.add(s);
    statusEl.textContent = text ?? statusText(s);
    micBtn.setAttribute("aria-label", s === "idle" ? "Start call" : s === "speaking" ? "Interrupt" : muted ? "Unmute" : "Mute");
  }

  const scrollDown = () => { convoBody.scrollTop = convoBody.scrollHeight; };

  function addRow(role, text = "") {
    emptyEl.hidden = true;
    const row = document.createElement("div");
    row.className = `row ${role}`;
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
    scrollDown();
    return row;
  }

  function addNote(text) {
    emptyEl.hidden = true;
    const div = document.createElement("div");
    div.className = "note"; div.textContent = text;
    logEl.appendChild(div);
    scrollDown();
  }

  function setLanguage(lang) {
    if (!lang) return;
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

  function analyserFor(mediaStreamTrack) {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const a = audioCtx.createAnalyser();
    a.fftSize = 256; a.smoothingTimeConstant = 0.6;
    audioCtx.createMediaStreamSource(new MediaStream([mediaStreamTrack])).connect(a);
    return a;
  }

  // ------------------------------------------------------------------ the call
  async function startCall() {
    setState("starting");
    const res = await fetch("/api/livekit/session", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice: voiceSel.value, pause: pauseSel.value, ...modelPrefs() }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `could not start a call (HTTP ${res.status})`);
    const call = await res.json();
    sessionId = call.session_id;
    agentName = call.agent_name || agentName;
    if (call.tts_fallback) {
      addNote("Sarvam's Indian voices are unavailable right now, so a backup OpenAI voice is speaking. " +
              "It switches back automatically once Sarvam works again.");
    }

    room = new LK.Room({ adaptiveStream: true, dynacast: true });
    agentJoined = new Promise((resolve) => { markAgentJoined = resolve; });
    room.on(LK.RoomEvent.ParticipantConnected, (p) => { agentIdentity = p.identity; markAgentJoined(); });
    room.registerTextStreamHandler("lk.transcription", onTranscript);
    room.on(LK.RoomEvent.TrackSubscribed, (track, pub, participant) => {
      if (track.kind !== LK.Track.Kind.Audio) return;
      agentIdentity = participant.identity;
      const el = track.attach();
      el.dataset.agentAudio = "1";
      document.body.appendChild(el);
      try { agentAnalyser = analyserFor(track.mediaStreamTrack); } catch { /* visualizer only */ }
    });
    room.on(LK.RoomEvent.TrackUnsubscribed, (track) => track.detach().forEach((el) => el.remove()));
    room.on(LK.RoomEvent.ParticipantAttributesChanged, (changed, participant) => {
      if (participant.isLocal) return;
      agentIdentity = participant.identity;
      if (changed["lk.agent.state"]) onAgentState(changed["lk.agent.state"]);
      if (changed["call.language"]) setLanguage(changed["call.language"]);
      if (changed["call.reply_ms"]) {   // measured by the agent: caller stopped talking -> first audio
        const ms = parseInt(changed["call.reply_ms"], 10);
        if (ms > 0) {
          userStoppedAt = 0;
          latencyEl.hidden = false;
          latencyEl.textContent = `Replied ${(ms / 1000).toFixed(1)} s after you stopped talking`;
        }
      }
    });
    room.on(LK.RoomEvent.Disconnected, () => { if (sessionId) endCall("The call ended. Tap the mic to start a new call."); });

    await room.connect(call.url, call.token);
    for (const p of room.remoteParticipants.values()) { agentIdentity = p.identity; markAgentJoined(); }
    await room.startAudio();
    try {
      await room.localParticipant.setMicrophoneEnabled(true, { echoCancellation: true, noiseSuppression: true, autoGainControl: true });
      const micPub = room.localParticipant.getTrackPublication(LK.Track.Source.Microphone);
      if (micPub?.track) { try { micAnalyser = analyserFor(micPub.track.mediaStreamTrack); } catch { /* ignore */ } }
    } catch (err) {               // no mic (refused or unavailable): the call goes on, typed
      muted = true;
      addNote("The microphone is blocked, so this call is text only: type below and the agent will answer aloud.");
    }
    startTimer();
    hintEl.textContent = "Just talk; there's no need to tap. Talking over the agent interrupts it.";
    setState("thinking", `Connecting you to ${agentName}…`);
    // No agent within 20 s means no voice worker is running for this LiveKit project: say so instead of waiting forever.
    const thisRoom = room;
    let joined = false;
    agentJoined.then(() => { joined = true; });
    setTimeout(() => {
      if (!joined && room === thisRoom) {
        endCall(`${agentName} couldn't join the call: the voice agent isn't running right now. Please try again later.`);
      }
    }, 20000);
  }

  function onAgentState(s) {
    if (s === "speaking") {
      if (userStoppedAt && typedAt) {   // typed turns; spoken turns get the agent's measurement (call.reply_ms)
        latencyEl.hidden = false;
        latencyEl.textContent = `Replied ${((performance.now() - userStoppedAt) / 1000).toFixed(1)} s after you sent it`;
      }
      userStoppedAt = 0; typedAt = false;
      setState("speaking");
    } else if (s === "thinking") setState("thinking");
    else if (s === "listening" || s === "idle") setState("listening");
  }

  async function onTranscript(reader, participantInfo) {
    const attrs = reader.info.attributes || {};
    const fromAgent = participantInfo.identity !== room?.localParticipant.identity;
    const segId = attrs["lk.segment_id"] || reader.info.id;
    let row = segments.get(segId);
    if (!row) { row = addRow(fromAgent ? "agent" : "user"); segments.set(segId, row); }
    const body = row.querySelector(".body");
    let text = "";
    try {
      for await (const chunk of reader) {
        text += chunk;
        body.textContent = text;        // one stream holds the segment so far (delta or full snapshot)
        scrollDown();
      }
    } catch { /* the call ended mid-sentence */ }
    if (!fromAgent && text.trim()) userStoppedAt = performance.now();
  }

  async function endCall(message) {
    const id = sessionId;
    sessionId = null;
    if (id) notifyEnd(id);
    const r = room; room = null;
    if (r) { try { await r.disconnect(); } catch { /* ignore */ } }
    document.querySelectorAll("audio[data-agent-audio]").forEach((el) => el.remove());
    micAnalyser = agentAnalyser = null; agentIdentity = null; muted = false; userStoppedAt = 0;
    segments.clear();
    clearInterval(timerId);
    timerEl.hidden = true; endCallBtn.hidden = true; langChip.hidden = true; latencyEl.hidden = true;
    logEl.innerHTML = "";
    emptyEl.hidden = false;
    hintEl.textContent = "";
    setState("idle", message);
  }

  // Ending a call triggers its sales evaluation on the server. Fire-and-forget.
  function notifyEnd(id) {
    try {
      fetch("/api/session/end", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: id }), keepalive: true }).catch(() => {});
    } catch { /* ignore */ }
  }
  window.addEventListener("pagehide", () => {
    if (sessionId) navigator.sendBeacon("/api/session/end", new Blob([JSON.stringify({ session_id: sessionId })], { type: "application/json" }));
  });

  async function interruptAgent() {
    if (!room || !agentIdentity) return;
    try { await room.localParticipant.performRpc({ destinationIdentity: agentIdentity, method: "interrupt", payload: "" }); }
    catch { /* the agent may have just finished */ }
  }

  async function sendText(text) {
    if (!text) return;
    try {
      if (!room) await startCall();
      // Text sent before the agent joins reaches nobody, so wait for it (it joins within a few seconds).
      await Promise.race([agentJoined, new Promise((_, no) => setTimeout(() => no(new Error("the agent didn't join")), 20000))]);
      addRow("user", text);
      userStoppedAt = performance.now(); typedAt = true;
      await room.localParticipant.sendText(text, { topic: "lk.chat" });
    } catch (err) {
      addNote(`Error: ${err.message}`);
    }
  }

  // ------------------------------------------------------------------ events
  micBtn.addEventListener("click", async () => {
    try {
      if (state === "starting") return;
      if (!room) return await startCall();
      if (state === "speaking") return interruptAgent();
      await room.localParticipant.setMicrophoneEnabled(muted);
      muted = !muted;
      setState(state);
    } catch (err) {
      const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
      await endCall(denied ? "Microphone permission is needed to talk. You can also type below." : `Couldn't start the call: ${err.message}`);
      if (!denied) addNote(`Error: ${err.message}`);
    }
  });

  $("textForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("textInput");
    const text = input.value.trim();
    if (!text || state === "starting") return;
    input.value = "";
    sendText(text);
  });
  for (const pill of document.querySelectorAll(".pill[data-text]")) pill.addEventListener("click", () => sendText(pill.dataset.text));
  endCallBtn.addEventListener("click", () => endCall("Call ended. Tap the mic to start a new call."));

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

  pauseSel.value = localStorage.getItem("pause") || "normal";
  pauseSel.addEventListener("change", () => localStorage.setItem("pause", pauseSel.value));
  const noteNextCall = () => { if (room) addNote("Settings changes apply from your next call."); };
  pauseSel.addEventListener("change", noteNextCall);

  function applyAgent() {
    agentName = voiceSel.selectedOptions[0]?.dataset.name || agentName;
    avatarEl.textContent = agentName[0];
    agentNameEl.textContent = agentName;
  }
  voiceSel.addEventListener("change", () => {
    localStorage.setItem("voice", voiceSel.value);
    applyAgent();
    if (room) endCall(`Voice changed to ${agentName}. Tap the mic to start a new call.`);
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
    el.addEventListener("change", () => { localStorage.setItem(`model_${kind}`, el.value); noteNextCall(); });
  }
  document.querySelector(".models .field-hint")?.replaceChildren("Changes apply from your next call.");
  loadVoices();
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
    if (state === "listening" && micAnalyser && !muted) { analyser = micAnalyser; color = "226, 35, 42"; }
    else if (state === "speaking" && agentAnalyser) { analyser = agentAnalyser; color = "31, 111, 209"; }
    let level = 0;
    if (analyser) {
      analyser.getByteFrequencyData(freq);
      const usable = Math.floor(analyser.frequencyBinCount * 0.7);
      for (let i = 0; i < BARS; i++) {
        const k = i < BARS / 2 ? i : BARS - 1 - i;
        const bin = Math.min(usable - 1, Math.floor((k / (BARS / 2)) * usable));
        smooth[i] += (freq[bin] / 255 - smooth[i]) * 0.35;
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
      g.strokeStyle = `rgba(${color}, ${0.35 + smooth[i] * 0.65})`;
      g.beginPath();
      g.moveTo(cx + Math.cos(a) * (base + 6), cy + Math.sin(a) * (base + 6));
      g.lineTo(cx + Math.cos(a) * (base + 6 + len), cy + Math.sin(a) * (base + 6 + len));
      g.stroke();
    }
  }
  requestAnimationFrame(draw);

  setState("idle");
  hintEl.textContent = "You'll pick English, Hindi or another Indian language first. Talk naturally; you can interrupt any time.";
})();
