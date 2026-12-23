// Observability page: list of calls, each call's sales evaluation and the trace of every turn.
// All user-supplied text (transcripts, tool output) goes into the DOM as text nodes, never as HTML.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);

  const KIND = {
    stt: { label: "Speech-to-text", short: "STT", color: "var(--s-stt)" },
    guardrail: { label: "Safety check", short: "Safety", color: "var(--s-guardrail)" },
    llm: { label: "LLM call", short: "LLM", color: "var(--s-llm)" },
    tool: { label: "Tool call", short: "Tool", color: "var(--s-tool)" },
    tts: { label: "Text-to-speech", short: "TTS", color: "var(--s-tts)" },
    memory: { label: "Memory load", short: "Memory", color: "var(--s-memory)" },
    wait: { label: "End-of-turn wait", short: "Turn end", color: "var(--l-wait)" },
  };
  const OUTCOME_LABEL = {
    application_started: "Application started", callback_booked: "Callback booked",
    interested_no_commitment: "Interested, no commitment", not_interested: "Not interested",
    dropped_early: "Dropped early", blocked_misuse: "Blocked (misuse)", other: "Other",
  };
  const CORE = new Set(["needs_based_pitch", "product_explanation", "objection_handling", "lead_capture", "faq_knowledge"]);
  const LANGS = { "en-IN": "English", "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "kn-IN": "Kannada",
    "ml-IN": "Malayalam", "mr-IN": "Marathi", "od-IN": "Odia", "pa-IN": "Punjabi", "ta-IN": "Tamil", "te-IN": "Telugu" };

  // Critical-path steps of a turn (end of the caller's speech -> first audio), in order. Colours reuse the span
  // kinds where the step is that work; the two waiting steps are neutral.
  const STEP = {
    end_of_turn: { label: "End-of-turn wait", color: "var(--l-wait)",
      help: "Silence plus turn detection before the agent starts. Over LiveKit this includes transcription." },
    stt_after_turn: { label: "Transcription after the turn", color: "var(--s-stt)",
      help: "Older HTTP-pipeline calls only: speech-to-text still running when the pause ended." },
    agent: { label: "Agent to first words", color: "var(--s-llm)",
      help: "From the start of the agent's turn until the first speakable clause (or the 'one moment' filler) goes to TTS. Includes the LLM's first token, any lookup, and waiting for the first clause to finish." },
    tts: { label: "First clip voiced", color: "var(--s-tts)", help: "Text-to-speech for the first clip." },
    handoff: { label: "Hand-off to playback", color: "var(--l-handoff)",
      help: "Decoding and queueing the first audio. Network time to the caller isn't measured." },
  };
  const STATS = [
    ["stt", "Speech-to-text (duration)", "ms", "Over LiveKit it runs inside the end-of-turn wait; over HTTP mostly during the pause."],
    ["llm_first_token", "LLM first token", "ms", "From the agent's request going out to OpenAI's first token (includes waiting for OpenAI to start). Calls before 24 Dec 2026 timed it from OpenAI's first event, so they read ~0.3–1 s lower."],
    ["llm_first_words", "LLM first words", "ms", "From the start of the agent's turn to the first words of the reply text."],
    ["llm_calls", "LLM calls per turn", "n", "More than one means a tool round trip."],
    ["tools", "Lookups (tool calls)", "ms", "Turns with a lookup only."],
    ["guardrail", "Safety check", "ms", "Runs in parallel with the reply; only delays risky-looking messages."],
    ["tts_clip", "TTS per clip", "ms", "Average over every clip of the reply."],
    ["whole_reply", "Whole reply voiced", "ms", "From the start of the agent's turn until the last clip is ready."],
  ];
  const latFilter = { transport: "", input: "voice", lookup: "" };
  let lat = null;            // /api/obs/latency payload

  // "Show from": only calls started (and turns spoken) at or after this time, in seconds; 0 = all time.
  let since = Number(localStorage.getItem("obsSince")) || 0;
  const callsInView = () => (list ? list.calls.filter((c) => !since || (c.started_at || 0) >= since) : []);
  const turnsInView = () => (lat ? lat.turns.filter((r) => !since || (r.ts || 0) >= since) : []);

  let token = localStorage.getItem("obsToken") || "";
  let list = null;           // /api/obs/calls payload
  let current = null;        // selected call (full)
  let tab = "eval";
  let pollTimer = null;
  const autoEvaluated = new Set();

  // ------------------------------------------------------------------ helpers
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style") el.style.cssText = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const fmtMs = (ms) => (ms == null ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(ms >= 10000 ? 0 : 1)} s` : `${Math.round(ms)} ms`);
  const fmtNum = (n) => (n == null ? "–" : Number(n).toLocaleString("en-IN"));
  function fmtTime(ts, withSec) {
    const d = new Date(ts * 1000), now = new Date();
    const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: withSec ? "2-digit" : undefined });
    return d.toDateString() === now.toDateString() ? time : `${d.toLocaleDateString([], { day: "numeric", month: "short" })}, ${time}`;
  }
  function duration(c) {
    const end = c.ended_at || c.updated_at;
    if (!end || !c.started_at) return "–";
    const s = Math.max(0, Math.round(end - c.started_at));
    return s >= 60 ? `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`;
  }
  const median = (xs) => {
    if (!xs.length) return null;
    const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const pct = (xs, p) => (xs.length ? [...xs].sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(p * xs.length))] : null);
  const modelShort = (m) => (m || "").replace(/^(sarvam|openai)\//, "");

  class AuthError extends Error {}
  async function api(path, opts = {}) {
    const res = await fetch(path, { ...opts, headers: { "X-Admin-Token": token, "Content-Type": "application/json" } });
    let body = null;
    try { body = await res.json(); } catch { /* empty */ }
    if (res.status === 403 || res.status === 503) throw new AuthError((body && body.detail) || "Not allowed");
    if (!res.ok) throw new Error((body && body.detail) || `HTTP ${res.status}`);
    return body;
  }

  function outcomeBadge(c) {
    const o = c.outcome;
    if (o === "application") return h("span", { class: "badge good" }, h("i", { class: "ico" }), "Application");
    if (o === "callback") return h("span", { class: "badge good" }, h("i", { class: "ico" }), "Callback");
    if (o === "blocked") return h("span", { class: "badge critical" }, h("i", { class: "ico" }), "Blocked");
    const ev = c.eval_outcome || (c.eval && c.eval.outcome);
    return h("span", { class: "badge" }, h("i", { class: "ico" }), ev ? OUTCOME_LABEL[ev] || ev : "No lead");
  }

  // ------------------------------------------------------------------ gate
  function showGate(msg) {
    $("app").hidden = true;
    $("refreshBtn").hidden = $("promptBtn").hidden = true;
    $("gate").hidden = false;
    $("gateError").hidden = !msg;
    $("gateError").textContent = msg || "";
    $("tokenInput").focus();
  }
  $("gateForm").addEventListener("submit", (e) => {
    e.preventDefault();
    token = $("tokenInput").value.trim();
    localStorage.setItem("obsToken", token);
    load();
  });

  // ------------------------------------------------------------------ list
  async function load() {
    try {
      [list, lat] = await Promise.all([api("/api/obs/calls"), api("/api/obs/latency").catch(() => null)]);
    } catch (err) {
      if (err instanceof AuthError) { localStorage.removeItem("obsToken"); return showGate(err.message); }
      $("noCalls").hidden = false;
      $("noCalls").textContent = `Couldn't load calls: ${err.message}`;
      return;
    }
    $("gate").hidden = true;
    $("app").hidden = false;
    $("refreshBtn").hidden = $("promptBtn").hidden = false;
    renderWindow();
    renderKpis();
    renderLatency();
    renderSessions();
    renderList();
    const id = location.hash.slice(1);
    if (id && (!current || current.id !== id)) select(id);
  }

  function renderKpis() {
    const calls = callsInView();
    const talked = calls.filter((c) => c.user_turns > 0);
    const apps = calls.filter((c) => c.outcome === "application").length;
    const cbs = calls.filter((c) => c.outcome === "callback").length;
    const scored = calls.filter((c) => c.score != null);
    const avg = scored.length ? Math.round(scored.reduce((a, c) => a + c.score, 0) / scored.length) : null;
    const spoken = turnsInView().filter((r) => r.input === "voice");
    const fa = spoken.length ? spoken.map((r) => r.total) : calls.flatMap((c) => c.first_audio_ms || []);
    const hot = calls.filter((c) => c.lead_temperature === "hot").length;
    const warm = calls.filter((c) => c.lead_temperature === "warm").length;
    const tile = (label, value, sub) => h("div", { class: "kpi" },
      h("div", { class: "k-label" }, label), h("div", { class: "k-value" }, value), h("div", { class: "k-sub" }, sub));
    $("kpis").replaceChildren(
      tile("Calls", fmtNum(calls.length), `${talked.length} with a conversation`),
      tile("Leads converted", talked.length ? `${Math.round(((apps + cbs) / talked.length) * 100)}%` : "–",
        `${apps} application${apps === 1 ? "" : "s"} · ${cbs} callback${cbs === 1 ? "" : "s"}`),
      tile("Avg sales score", avg == null ? "–" : `${avg}/100`, `${scored.length} evaluated`),
      tile("Median reply time", fa.length ? fmtMs(median(fa)) : "–", fa.length ? `end of speech to first audio · p90 ${fmtMs(pct(fa, 0.9))}` : "end of speech to first audio"),
      tile("Hot leads", fmtNum(hot), `${warm} warm`),
    );
  }

  // ------------------------------------------------------------------ time window ("show from")
  const pad2 = (n) => String(n).padStart(2, "0");
  const toLocalInput = (ts) => { const d = new Date(ts * 1000);
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}T${pad2(d.getHours())}:${pad2(d.getMinutes())}`; };
  function setSince(ts) {
    since = ts ? Math.floor(ts) : 0;
    try { since ? localStorage.setItem("obsSince", String(since)) : localStorage.removeItem("obsSince"); } catch { /* ignore */ }
    renderWindow(); renderKpis(); renderLatency(); renderSessions(); renderList();
  }
  function renderWindow() {
    const now = Date.now() / 1000;
    const today = new Date(); today.setHours(0, 0, 0, 0);
    const presets = [["Last 15 min", now - 900], ["Last hour", now - 3600], ["Today", today / 1000], ["All time", 0]];
    const input = h("input", { type: "datetime-local", id: "sinceInput", value: since ? toLocalInput(since) : "",
      "aria-label": "Show calls from this date and time",
      onchange: (e) => setSince(e.target.value ? new Date(e.target.value).getTime() / 1000 : 0) });
    const total = list.calls.length, shown = callsInView().length;
    $("window").replaceChildren(
      h("label", { for: "sinceInput" }, "Show calls from"), input,
      h("div", { class: "presets" }, presets.map(([label, ts]) => h("button", {
        class: `btn sm${(!ts && !since) ? " on" : ""}`, type: "button", onclick: () => setSince(ts) }, label))),
      h("span", { class: "muted" }, since ? `${shown} of ${total} calls since ${fmtTime(since)}` : `All ${total} calls`));
  }

  // ------------------------------------------------------------------ latency by step
  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

  // Every step's numbers over a set of turn breakdowns. Waiting steps only count turns where they apply.
  function stepStats(rows) {
    return Object.keys(STEP).map((k) => {
      const xs = rows.filter((r) => !(k === "end_of_turn" || k === "stt_after_turn") || r.input === "voice")
        .map((r) => r.steps[k]).filter((v) => v != null);
      return { key: k, ...STEP[k], n: xs.length, avg: mean(xs), p50: median(xs), p90: pct(xs, 0.9) };
    }).filter((s) => s.n && s.avg >= 1);
  }

  function showTipNodes(cx, cy, nodes) {
    tip.replaceChildren(...nodes.filter(Boolean));
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(window.innerWidth - r.width - 8, cx + 14)}px`;
    tip.style.top = `${Math.min(window.innerHeight - r.height - 8, cy + 14)}px`;
  }

  // A horizontal stacked bar of steps. `parts` = [{key, label, color, value, tipLines}]; `scale` = ms for 100%.
  function stackBar(parts, scale, { big = false, labels = true } = {}) {
    const total = parts.reduce((a, p) => a + p.value, 0);
    const max = scale || total || 1;
    return h("div", { class: `stack${big ? " big" : ""}`, role: "img",
      "aria-label": parts.map((p) => `${p.label} ${fmtMs(p.value)}`).join(", ") },
      parts.filter((p) => p.value > 0).map((p) => h("span", {
        class: "seg", style: `width:${(p.value / max) * 100}%;background:${p.color}`,
        onpointermove: (e) => showTipNodes(e.clientX, e.clientY, [h("strong", {}, fmtMs(p.value)),
          h("span", { class: "t-name" }, p.label), ...(p.tipLines || []).map((l) => h("span", {}, l))]),
        onpointerleave: hideTip,
      }, labels && p.value / max > 0.09 ? h("em", {}, fmtMs(p.value)) : null)));
  }

  function latFilters() {
    const sel = (key, label, opts) => h("label", { class: "lat-filter" }, h("span", {}, label),
      h("select", { onchange: (e) => { latFilter[key] = e.target.value; renderLatency(); } },
        opts.map(([v, t]) => h("option", { value: v, selected: latFilter[key] === v }, t))));
    return h("div", { class: "lat-filters" },
      sel("transport", "Voice path", [["", "All"], ["livekit", "LiveKit"], ["http", "HTTP (older calls)"]]),
      sel("input", "Turns", [["voice", "Spoken"], ["typed", "Typed"], ["", "All"]]),
      sel("lookup", "Lookups", [["", "All turns"], ["no", "Without a lookup"], ["yes", "With a lookup"]]));
  }

  function renderLatency() {
    const el = $("latency");
    if (!lat) { el.hidden = true; return; }
    el.hidden = false;
    const rows = turnsInView().filter((r) => (!latFilter.transport || r.transport === latFilter.transport)
      && (!latFilter.input || r.input === latFilter.input)
      && (!latFilter.lookup || r.lookup === (latFilter.lookup === "yes")));
    const head = h("div", { class: "lat-head" },
      h("div", {}, h("h2", {}, "Latency by step"),
        h("p", { class: "muted" }, "Every turn's reply time split into the steps it waited on, from the end of the caller's speech to the first audio. Averaged over the turns below.")),
      latFilters());
    if (!rows.length) {
      el.replaceChildren(head, h("p", { class: "muted pad" }, "No turns match these filters."));
      return;
    }
    const steps = stepStats(rows);
    const totals = rows.map((r) => r.total);
    const avgTotal = steps.reduce((a, s) => a + s.avg, 0);
    const calls = new Set(rows.map((r) => r.call_id)).size;
    const parts = steps.map((s) => ({ ...s, value: s.avg,
      tipLines: [`median ${fmtMs(s.p50)} · p90 ${fmtMs(s.p90)}`, `${Math.round((s.avg / avgTotal) * 100)}% of the reply time`, s.help] }));

    const headline = h("div", { class: "lat-headline" },
      h("div", { class: "lat-total" }, h("span", { class: "k-label" }, "Average reply time"),
        h("b", {}, fmtMs(avgTotal)),
        h("span", { class: "muted" }, `median ${fmtMs(median(totals))} · p90 ${fmtMs(pct(totals, 0.9))} · ${rows.length} turn${rows.length === 1 ? "" : "s"} in ${calls} call${calls === 1 ? "" : "s"}`)),
      h("div", { class: "lat-bar" }, stackBar(parts, avgTotal, { big: true }),
        h("div", { class: "lat-legend" }, steps.map((s) => h("span", {}, h("i", { style: `background:${s.color}` }), `${s.label} `, h("b", {}, fmtMs(s.avg)))))));

    const table = h("div", { class: "scroll" }, h("table", { class: "lat-table" },
      h("thead", {}, h("tr", {}, ["Step", "Average", "Median", "p90", "Share", "Turns"].map((c, i) => h("th", { class: i ? "num" : null }, c)))),
      h("tbody", {},
        steps.map((s) => h("tr", { title: s.help },
          h("td", {}, h("i", { class: "sw", style: `background:${s.color}` }), s.label),
          h("td", { class: "num" }, fmtMs(s.avg)), h("td", { class: "num" }, fmtMs(s.p50)), h("td", { class: "num" }, fmtMs(s.p90)),
          h("td", { class: "num" }, `${Math.round((s.avg / avgTotal) * 100)}%`), h("td", { class: "num" }, fmtNum(s.n)))),
        h("tr", { class: "total" }, h("td", {}, "Reply time (end of speech to first audio)"),
          h("td", { class: "num" }, fmtMs(mean(totals))), h("td", { class: "num" }, fmtMs(median(totals))),
          h("td", { class: "num" }, fmtMs(pct(totals, 0.9))), h("td", { class: "num" }, "100%"), h("td", { class: "num" }, fmtNum(rows.length)))),
    ));

    const support = h("div", { class: "scroll" }, h("table", { class: "lat-table" },
      h("thead", {}, h("tr", {}, ["Supporting work (overlaps the steps above)", "Average", "Median", "p90", "Turns"].map((c, i) => h("th", { class: i ? "num" : null }, c)))),
      h("tbody", {}, STATS.map(([k, label, unit, help]) => {
        const xs = rows.map((r) => r.stats[k]).filter((v) => v != null);
        if (!xs.length) return null;
        const f = unit === "n" ? (v) => (v == null ? "–" : v.toFixed(1)) : fmtMs;
        return h("tr", { title: help }, h("td", {}, label), h("td", { class: "num" }, f(mean(xs))),
          h("td", { class: "num" }, f(median(xs))), h("td", { class: "num" }, f(pct(xs, 0.9))), h("td", { class: "num" }, fmtNum(xs.length)));
      }))));

    el.replaceChildren(head, headline, h("div", { class: "lat-cols" },
      h("div", {}, h("h3", {}, "Each turn, most recent last"), trend(rows)),
      h("div", {}, table, support)));
  }

  // Recent turns as stacked columns, one per turn, so a slow step stands out. Click a column to open its call.
  function trend(rows) {
    const recent = [...rows].sort((a, b) => (a.ts || 0) - (b.ts || 0)).slice(-40);
    const max = Math.max(...recent.map((r) => r.total), 1);
    return h("div", { class: "trend" },
      h("div", { class: "trend-scale" }, h("span", {}, fmtMs(max)), h("span", {}, "0")),
      h("div", { class: "trend-cols" }, recent.map((r) => h("button", {
        class: "trend-col", type: "button", "aria-label": `Turn at ${fmtTime(r.ts, true)}: ${fmtMs(r.total)}`,
        onclick: () => { tab = "turns"; select(r.call_id, true); },
        onpointermove: (e) => showTipNodes(e.clientX, e.clientY, [h("strong", {}, fmtMs(r.total)),
          h("span", { class: "t-name" }, `${fmtTime(r.ts, true)} · ${r.transport === "livekit" ? "LiveKit" : "HTTP"} · ${r.input}${r.lookup ? " · lookup" : ""}`),
          ...Object.keys(STEP).filter((k) => r.steps[k] >= 1).map((k) => h("span", {}, `${STEP[k].label}: ${fmtMs(r.steps[k])}`)),
          h("span", { class: "t-name" }, "Click to open the call")]),
        onpointerleave: hideTip,
      }, h("span", { class: "trend-stack", style: `height:${(r.total / max) * 100}%` },
        Object.keys(STEP).filter((k) => r.steps[k] >= 1).map((k) => h("i", { style: `flex:${r.steps[k]} 0 0;background:${STEP[k].color}` })))))));
  }

  // ------------------------------------------------------------------ sessions: tokens, cost, latency
  const fmtUsd = (v) => (v == null ? "–" : v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(3)}`);
  const fmtK = (n) => (n == null ? "–" : n >= 1000 ? `${(n / 1000).toFixed(n >= 100000 ? 0 : 1)}k` : String(n));
  const TOK = {
    cached: { label: "Cached input", color: "var(--tok-cached)" },
    fresh: { label: "New input", color: "var(--s-llm)" },
    output: { label: "Output", color: "var(--tok-out)" },
  };

  // One row per call: summed tokens and cost, averaged latencies, over the turns in view.
  function sessionRows(turns) {
    const by = new Map();
    for (const r of turns) {
      if (!by.has(r.call_id)) by.set(r.call_id, []);
      by.get(r.call_id).push(r);
    }
    return [...by.entries()].map(([id, rs]) => {
      const tok = rs.reduce((a, r) => { const t = r.tokens || {}; a.input += t.input || 0; a.cached += t.cached || 0; a.output += t.output || 0; return a; }, { input: 0, cached: 0, output: 0 });
      const costs = rs.map((r) => r.cost_usd);
      const ttft = rs.map((r) => r.stats.llm_first_token).filter((v) => v != null);
      const totals = rs.map((r) => r.total);
      const voice = rs.filter((r) => r.input === "voice");
      const avgOf = (xs) => mean(xs.filter((v) => v != null));
      return {
        id, start: Math.min(...rs.map((r) => r.ts || Infinity)), turns: rs.length, tok,
        cost: costs.some((c) => c == null) ? null : costs.reduce((a, b) => a + b, 0),
        ttft: mean(ttft), ttftExact: rs.every((r) => r.ttft_from_request),
        reply: mean(totals), replyP50: median(totals), replyMax: Math.max(...totals),
        eot: avgOf(voice.map((r) => r.steps.end_of_turn)), agent: avgOf(rs.map((r) => r.steps.agent)),
        tts: avgOf(rs.map((r) => r.steps.tts)), guard: avgOf(rs.map((r) => r.stats.guardrail)),
      };
    }).sort((a, b) => a.start - b.start);
  }

  // Columns per session, most recent last; `parts(s)` = [{key, value}] stacked bottom-up. Click opens the call.
  function sessionColumns(rows, parts, fmt, title) {
    const max = Math.max(...rows.map((s) => parts(s).reduce((a, p) => a + p.value, 0)), 1);
    return h("div", { class: "sess-chart" }, h("h3", {}, title),
      h("div", { class: "trend" },
        h("div", { class: "trend-scale" }, h("span", {}, fmt(max)), h("span", {}, "0")),
        h("div", { class: "trend-cols" }, rows.map((s) => {
          const ps = parts(s), sum = ps.reduce((a, p) => a + p.value, 0);
          return h("button", {
            class: "trend-col", type: "button", "aria-label": `Session at ${fmtTime(s.start)}: ${fmt(sum)}`,
            onclick: () => { tab = "turns"; select(s.id, true); },
            onpointermove: (e) => showTipNodes(e.clientX, e.clientY, [h("strong", {}, fmt(sum)),
              h("span", { class: "t-name" }, `${fmtTime(s.start)} · ${s.turns} turn${s.turns === 1 ? "" : "s"}`),
              ...ps.map((p) => h("span", {}, `${TOK[p.key].label}: ${fmt(p.value)}`)),
              h("span", {}, `Cost ${fmtUsd(s.cost)}`), h("span", { class: "t-name" }, "Click to open the call")]),
            onpointerleave: hideTip,
          }, h("span", { class: "trend-stack", style: `height:${(sum / max) * 100}%` },
            ps.filter((p) => p.value > 0).map((p) => h("i", { style: `flex:${p.value} 0 0;background:${TOK[p.key].color}` }))));
        }))),
      h("div", { class: "lat-legend" }, parts(rows[0]).map((p) =>
        h("span", {}, h("i", { style: `background:${TOK[p.key].color}` }), TOK[p.key].label))));
  }

  function renderSessions() {
    const el = $("sessions");
    if (!lat) { el.hidden = true; return; }
    el.hidden = false;
    const all = sessionRows(turnsInView());
    const head = h("div", { class: "lat-head" }, h("div", {}, h("h2", {}, "Sessions: tokens, cost and latency"),
      h("p", { class: "muted" }, "One row per call in the time window. Tokens and cost are the sales agent's OpenAI calls at OpenAI's list prices; the safety check (~250 tokens a turn) and Sarvam speech aren't included.")));
    if (!all.length) { el.replaceChildren(head, h("p", { class: "muted pad" }, "No sessions in this time window.")); return; }
    const rows = all.slice(-30);
    const priced = all.filter((s) => s.cost != null);
    const sum = (xs) => xs.reduce((a, b) => a + b, 0);
    const tIn = sum(all.map((s) => s.tok.input)), tCached = sum(all.map((s) => s.tok.cached));
    const kpi = (label, value, sub) => h("div", { class: "sess-kpi" }, h("span", { class: "k-label" }, label), h("b", {}, value), sub ? h("span", { class: "muted" }, sub) : null);
    const kpis = h("div", { class: "sess-kpis" },
      kpi("Sessions", fmtNum(all.length), `${fmtNum(sum(all.map((s) => s.turns)))} turns`),
      kpi("Cost per session", fmtUsd(priced.length ? sum(priced.map((s) => s.cost)) / priced.length : null),
        priced.length ? `${fmtUsd(sum(priced.map((s) => s.cost)))} in total` : "model not priced"),
      kpi("Input tokens per session", fmtK(Math.round(tIn / all.length)), `${tIn ? Math.round((tCached / tIn) * 100) : 0}% cached`),
      kpi("Output tokens per session", fmtK(Math.round(sum(all.map((s) => s.tok.output)) / all.length))),
      kpi("Time to first token", fmtMs(mean(all.map((s) => s.ttft).filter((v) => v != null))), "average per session"),
      kpi("Reply time", fmtMs(mean(all.map((s) => s.reply))), "average per session"));
    const charts = h("div", { class: "sess-charts" },
      sessionColumns(rows, (s) => [{ key: "cached", value: s.tok.cached }, { key: "fresh", value: s.tok.input - s.tok.cached }], fmtK, "Input tokens per session"),
      sessionColumns(rows, (s) => [{ key: "output", value: s.tok.output }], fmtK, "Output tokens per session"));
    const cols = [["Session", null], ["Turns", "num"], ["Input", "num"], ["Cached", "num"], ["Output", "num"], ["Cost", "num"],
      ["First token", "num", "Average time to the first token, from the request going out"], ["Reply avg", "num"], ["Reply median", "num"],
      ["Reply max", "num"], ["End of turn", "num"], ["Agent", "num", "Agent to first words"], ["TTS", "num", "First clip voiced"],
      ["Safety check", "num", "Runs alongside the reply"]];
    const open = (id) => { tab = "turns"; select(id, true); };
    const table = h("div", { class: "scroll" }, h("table", { class: "lat-table sess-table" },
      h("thead", {}, h("tr", {}, cols.map(([c, cls, t]) => h("th", { class: cls, title: t }, c)))),
      h("tbody", {}, [...all].reverse().map((s) => h("tr", { class: "clickable", tabindex: "0", title: "Open the call",
        onclick: () => open(s.id), onkeydown: (e) => { if (e.key === "Enter") open(s.id); } },
        h("td", {}, fmtTime(s.start)), h("td", { class: "num" }, fmtNum(s.turns)),
        h("td", { class: "num" }, fmtNum(s.tok.input)), h("td", { class: "num" }, fmtNum(s.tok.cached)), h("td", { class: "num" }, fmtNum(s.tok.output)),
        h("td", { class: "num" }, fmtUsd(s.cost)),
        h("td", { class: "num", title: s.ttftExact ? null : "Older turns: timed from OpenAI's first event, so lower than the real wait" }, `${fmtMs(s.ttft)}${s.ttftExact ? "" : "*"}`),
        h("td", { class: "num" }, fmtMs(s.reply)), h("td", { class: "num" }, fmtMs(s.replyP50)), h("td", { class: "num" }, fmtMs(s.replyMax)),
        h("td", { class: "num" }, fmtMs(s.eot)), h("td", { class: "num" }, fmtMs(s.agent)), h("td", { class: "num" }, fmtMs(s.tts)),
        h("td", { class: "num" }, fmtMs(s.guard)))))));
    const note = all.some((s) => !s.ttftExact) ? h("p", { class: "muted small" }, "* Timed from OpenAI's first event (older calls), so the first token reads lower than the real wait.") : null;
    el.replaceChildren(head, kpis, charts, table, note);
  }

  function renderList() {
    const f = $("outcomeFilter").value, q = $("search").value.trim().toLowerCase();
    const inView = callsInView();
    const calls = inView.filter((c) => {
      if (f === "none" ? c.outcome && c.outcome !== null : f && c.outcome !== f) return false;
      if (q && !(`${c.id} ${c.summary || ""} ${c.agent_name || ""}`.toLowerCase().includes(q))) return false;
      return true;
    });
    $("callCount").textContent = `${calls.length} of ${inView.length}`;
    $("noCalls").hidden = inView.length > 0;
    if (!inView.length) $("noCalls").textContent = since ? `No calls since ${fmtTime(since)}.` : "No calls yet. Make a call on the agent page and it will show up here.";
    $("callList").replaceChildren(...calls.map((c) => {
      const scoreEl = c.score != null ? h("span", { class: "score" }, `${c.score}/100`)
        : h("span", { class: "muted" }, c.eval_status === "running" ? "Evaluating…" : c.user_turns ? "Not evaluated" : "No turns");
      const li = h("li", {
        class: "call-item", tabindex: "0", role: "button", "aria-current": current && current.id === c.id ? "true" : "false",
        onclick: () => select(c.id), onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(c.id); } },
      },
      h("div", { class: "ci-top" }, h("span", { class: "ci-time" }, fmtTime(c.started_at)), scoreEl),
      h("div", { class: "ci-meta" }, outcomeBadge(c), h("span", {}, `${c.user_turns || 0} turns`), h("span", {}, duration(c)),
        c.language ? h("span", {}, LANGS[c.language] || c.language) : null,
        c.models ? h("span", {}, modelShort(c.models.llm)) : null),
      c.summary ? h("div", { class: "ci-sum" }, c.summary) : null);
      return li;
    }));
  }
  $("outcomeFilter").addEventListener("change", renderList);
  $("search").addEventListener("input", renderList);
  $("refreshBtn").addEventListener("click", async () => { await load(); if (current) select(current.id, true); });

  // ------------------------------------------------------------------ detail
  async function select(id, keepTab) {
    clearTimeout(pollTimer);
    if (location.hash.slice(1) !== id) history.replaceState(null, "", `#${id}`);
    let call;
    try { call = await api(`/api/obs/calls/${encodeURIComponent(id)}`); } catch (err) {
      if (err instanceof AuthError) return showGate(err.message);
      $("detailEmpty").hidden = false; $("detailBody").hidden = true;
      $("detailEmpty").querySelector(".muted").textContent = `Couldn't open this call: ${err.message}`;
      return;
    }
    current = call;
    if (!keepTab) tab = call.eval_status === "done" || !call.turn_list.length ? "eval" : "turns";
    document.querySelector(".obs-grid").classList.add("has-detail");
    renderList();
    renderDetail();
    maybeAutoEvaluate();
    if (call.eval_status === "running") pollTimer = setTimeout(() => select(id, true), 3000);
  }

  function maybeAutoEvaluate() {
    const c = current;
    if (!c || c.eval_status !== "none" || !c.turn_list.length || autoEvaluated.has(c.id)) return;
    const idleMin = (Date.now() / 1000 - (c.updated_at || c.started_at)) / 60;
    if (c.ended_at || idleMin > 10) { autoEvaluated.add(c.id); evaluate(); }
  }

  async function evaluate() {
    const id = current.id;
    const model = $("evalModel") ? $("evalModel").value : undefined;
    current.eval_status = "running";
    renderDetail();
    try {
      const call = await api(`/api/obs/calls/${encodeURIComponent(id)}/evaluate`, { method: "POST", body: JSON.stringify({ model }) });
      if (current && current.id === id) { current = call; tab = "eval"; renderDetail(); }
    } catch (err) {
      if (current && current.id === id) { current.eval_status = "error"; current.eval_error = err.message; renderDetail(); }
    }
    load();
  }

  function renderDetail() {
    const c = current;
    $("detailEmpty").hidden = true;
    const body = $("detailBody");
    body.hidden = false;
    const evalModels = (list && list.models.llm.options) || [];
    const sel = h("select", { id: "evalModel", "aria-label": "Evaluator model" },
      evalModels.map((m) => h("option", { value: m.id, selected: m.id === (c.eval_model || list.evaluator) }, m.label)));
    const running = c.eval_status === "running";
    const models = (c.models_used || []).map((sig) => sig.split("|"));
    body.replaceChildren(
      h("div", { class: "d-head" },
        h("div", { class: "d-title" },
          h("div", {},
            h("button", { class: "btn sm back", type: "button", onclick: closeDetail }, "‹ Calls"),
            h("h2", {}, `Call at ${fmtTime(c.started_at, true)}`),
            h("div", { class: "muted" }, `${c.id} · ${duration(c)} · ${c.agent_name || ""} (${c.voice || ""})${c.ended_at ? " · ended" : ""}`)),
          h("div", { class: "d-actions" }, sel,
            h("button", { class: "btn sm primary", type: "button", disabled: running || !c.turn_list.length, onclick: evaluate },
              running ? "Evaluating…" : c.eval_status === "done" ? "Re-evaluate" : "Evaluate"))),
        h("div", { class: "chips-row" }, outcomeBadge(c),
          c.language ? h("span", { class: "chip" }, LANGS[c.language] || c.language) : null,
          ...(c.leads || []).map((l) => h("span", { class: "chip" }, `${l.type} ${l.reference}`)),
          ...models.map(([s, l, t]) => h("span", { class: "chip", title: "STT · LLM · TTS" }, `${modelShort(s)} · ${l} · ${modelShort(t)}`)))),
      h("div", { class: "tabs", role: "tablist" },
        tabBtn("eval", "Sales evaluation"), tabBtn("turns", `Turns & traces (${c.turn_list.length})`)),
      tab === "eval" ? evalPanel(c) : turnsPanel(c),
    );
  }
  function tabBtn(id, label) {
    return h("button", { class: "tab", role: "tab", type: "button", "aria-selected": tab === id ? "true" : "false",
      onclick: () => { tab = id; renderDetail(); } }, label);
  }
  function closeDetail() {
    current = null;
    history.replaceState(null, "", location.pathname);
    document.querySelector(".obs-grid").classList.remove("has-detail");
    $("detailBody").hidden = true; $("detailEmpty").hidden = false;
    renderList();
  }

  // ------------------------------------------------------------------ evaluation panel
  function evalPanel(c) {
    const ev = c.eval;
    if (c.eval_status !== "done" || !ev) {
      const msg = {
        running: "Evaluating this call… usually 15–30 seconds.",
        error: `Evaluation failed: ${c.eval_error || "unknown error"}`,
        skipped: "Nothing to evaluate: the customer never spoke.",
      }[c.eval_status] || (c.turn_list.length
        ? "Not evaluated yet. Calls are graded automatically when they end; you can also run it now."
        : "Nothing to evaluate: the customer never spoke.");
      return h("div", { class: "panel" }, h("div", { class: "eval-state" }, running(c) ? h("span", { class: "spin" }) : null, msg));
    }
    const labels = ev.criteria_labels || {};
    const order = (list && list.criteria.map((x) => x.key)) || Object.keys(ev.criteria);
    const fact = (label, value) => h("div", { class: "fact" }, h("div", { class: "f-label" }, label), h("div", { class: "f-value" }, value));
    return h("div", { class: "panel", role: "tabpanel" },
      h("div", { class: "hero" },
        h("div", { class: "hero-score", style: `--p:${ev.overall_score}`, role: "img", "aria-label": `Overall sales score ${ev.overall_score} out of 100` },
          h("div", {}, h("span", {}, ev.overall_score), h("small", {}, "of 100"))),
        h("div", { class: "facts" },
          fact("Outcome", OUTCOME_LABEL[ev.outcome] || ev.outcome),
          fact("Lead temperature", ev.lead_temperature[0].toUpperCase() + ev.lead_temperature.slice(1)),
          fact("Conversion likelihood", `${ev.conversion_likelihood}%`),
          fact("Card pitched", ev.recommended_card),
          fact("Best-fit card", ev.best_fit_card),
          fact("Graded by", `${c.eval_model || "–"} · ${fmtMs(c.eval_ms)}`))),
      h("div", { class: "section" }, h("h3", {}, "Summary"), h("p", { class: "prose" }, ev.summary)),
      h("div", { class: "section" }, h("h3", {}, "Customer profile"), h("p", { class: "prose" }, ev.customer_profile)),
      h("div", { class: "section" }, h("h3", {}, "Scorecard"),
        h("div", { class: "criteria" }, order.filter((k) => ev.criteria[k]).map((k) => {
          const cr = ev.criteria[k], s = cr.score;
          return h("div", { class: "crit" },
            h("div", { class: "crit-top" },
              h("div", { class: "crit-name" }, labels[k] || k, CORE.has(k) ? h("span", { class: "req" }, "core") : null),
              h("div", { class: "meter", role: "img", "aria-label": s == null ? "not applicable" : `${s} out of 5` },
                h("i", { style: `width:${s == null ? 0 : (s / 5) * 100}%` })),
              h("div", { class: "crit-score" }, s == null ? "n/a" : `${s}/5`)),
            h("div", { class: "crit-body" },
              h("div", {}, cr.evidence),
              cr.improvement ? h("div", { class: "imp" }, h("b", {}, "Do better: "), cr.improvement) : null));
        }))),
      h("div", { class: "lists" },
        listCard("Strengths", ev.strengths),
        listCard("Top improvements", ev.improvements),
        listCard("Missed opportunities", ev.missed_opportunities),
        ev.compliance_flags && ev.compliance_flags.length ? listCard("Compliance flags", ev.compliance_flags, "flag") : null),
      ev.turn_notes && ev.turn_notes.length ? h("div", { class: "section" }, h("h3", {}, "Turn-by-turn coaching"),
        ev.turn_notes.map((n) => h("div", { class: "note-turn" },
          h("div", {}, h("b", {}, `T${n.turn}: `), n.issue),
          h("div", { class: "better" }, "Better: ", `“${n.better_reply}”`)))) : null,
    );
  }
  const running = (c) => c.eval_status === "running";
  function listCard(title, items, cls) {
    if (!items || !items.length) return null;
    return h("div", { class: `list-card ${cls || ""}` }, h("h4", {}, title), h("ul", {}, items.map((x) => h("li", {}, x))));
  }

  // ------------------------------------------------------------------ turns & waterfall
  function turnsPanel(c) {
    if (!c.turn_list.length) return h("div", { class: "panel" }, h("p", { class: "muted" }, "No turns recorded for this call."));
    return h("div", { class: "panel", role: "tabpanel" },
      h("div", { class: "legend", "aria-label": "Span colours" },
        Object.values(KIND).map((k) => h("span", {}, h("i", { style: `background:${k.color}` }), k.label)),
        h("span", {}, h("i", { style: "background:none;border-left:2px dashed var(--navy);width:2px;border-radius:0" }), "First audio")),
      callLatency(c),
      h("div", { class: "turn", style: "border-style:dashed" }, h("div", { class: "turn-convo" },
        h("div", { class: "say say-agent" }, h("span", { class: "who" }, "T0 · Agent opening"), c.greeting || "(greeting)"))),
      c.turn_list.map((t, i) => turnCard(t, i + 1)));
  }

  function callLatency(c) {
    const rows = c.turn_list.map((t) => t.latency).filter(Boolean);
    if (!rows.length) return null;
    const steps = stepStats(rows);
    const avg = steps.reduce((a, s) => a + s.avg, 0);
    return h("div", { class: "call-lat" },
      h("div", { class: "call-lat-head" }, h("b", {}, "Average reply time in this call "), h("span", {}, fmtMs(avg)),
        h("span", { class: "muted" }, ` over ${rows.length} turn${rows.length === 1 ? "" : "s"}`)),
      callUsage(rows),
      stackBar(steps.map((s) => ({ ...s, value: s.avg, tipLines: [`median ${fmtMs(s.p50)} · p90 ${fmtMs(s.p90)}`] })), avg),
      h("div", { class: "lat-legend" }, steps.map((s) => h("span", {}, h("i", { style: `background:${s.color}` }), `${s.label} `, h("b", {}, fmtMs(s.avg))))));
  }

  // Tokens, cost and time to first token for the whole call (same numbers as its row in the Sessions table).
  function callUsage(rows) {
    const s = sessionRows(rows.map((r) => ({ ...r, call_id: "this" })))[0];
    if (!s) return null;
    const item = (label, value) => h("span", {}, `${label} `, h("b", {}, value));
    return h("div", { class: "call-usage" },
      item("Input", `${fmtNum(s.tok.input)} (${fmtNum(s.tok.cached)} cached)`), item("Output", fmtNum(s.tok.output)),
      item("Cost", fmtUsd(s.cost)), item("First token", `${fmtMs(s.ttft)}${s.ttftExact ? "" : "*"}`),
      item("Reply median", fmtMs(s.replyP50)), item("Reply max", fmtMs(s.replyMax)));
  }

  function turnLatency(t) {
    const l = t.latency;
    if (!l) return null;
    const parts = Object.keys(STEP).filter((k) => l.steps[k] >= 1).map((k) => ({ key: k, ...STEP[k], value: l.steps[k], tipLines: [STEP[k].help] }));
    return h("div", { class: "turn-lat" },
      h("span", { class: "turn-lat-label" }, "Reply time ", h("b", {}, fmtMs(l.total))),
      stackBar(parts, null, { labels: true }),
      h("span", { class: "turn-lat-parts muted" }, parts.map((p) => `${p.label.toLowerCase()} ${fmtMs(p.value)}`).join(" · ")));
  }

  function turnCard(t, n) {
    const tm = t.timings || {};
    const spans = t.spans || [];
    const flags = [
      t.input_mode === "text" ? "typed" : "voice",
      t.interrupted ? `interrupted at ${Math.round((t.heard_fraction || 0) * 100)}%` : null,
      t.held_for_guardrail ? "held for safety check" : null,
      t.retracted ? "retracted" : null,
      t.blocked ? "blocked" : null,
    ].filter(Boolean);
    const llmCalls = spans.filter((s) => s.kind === "llm");
    const tokens = llmCalls.reduce((a, s) => { const u = s.usage || {}; a.i += u.input || 0; a.c += u.cached || 0; a.o += u.output || 0; return a; }, { i: 0, c: 0, o: 0 });
    return h("article", { class: "turn" },
      h("div", { class: "turn-head" },
        h("div", {}, h("b", {}, `T${n}`), h("span", { class: "muted" }, ` · ${fmtTime(t.ts, true)}`)),
        h("div", { class: "chips-row" },
          h("span", { class: "chip", title: "From the moment the caller stopped talking (or sent a typed message) to the first audio of the reply" },
            `reply ${fmtMs(t.latency ? t.latency.total : tm.first_audio_ms)}`),
          h("span", { class: "chip" }, `total ${fmtMs(tm.total_ms)}`),
          tm.pause_ms != null ? h("span", { class: "chip", title: "Silence the browser waited for before sending the turn (end-of-turn detection)" }, `pause ${fmtMs(tm.pause_ms)}`) : null,
          tm.stt_early_ms != null ? h("span", { class: "chip", title: "Transcribed during the pause; only the part after the pause delays the reply" }, `early STT ${fmtMs(tm.stt_early_ms)} (${fmtMs(tm.stt_wait_ms || 0)} after pause)`) : null,
          h("span", { class: "chip" }, `${llmCalls.length} LLM call${llmCalls.length === 1 ? "" : "s"} · ${fmtNum(tokens.i)} in (${fmtNum(tokens.c)} cached) · ${fmtNum(tokens.o)} out`),
          t.trace_id ? h("a", { class: "chip", href: `https://platform.openai.com/traces/trace?trace_id=${encodeURIComponent(t.trace_id)}`, target: "_blank", rel: "noopener" }, "OpenAI trace ↗") : null)),
      h("div", { class: "turn-convo" },
        h("div", { class: "say say-user" }, h("span", { class: "who" }, `Customer · ${flags.join(" · ")}`), t.user_text),
        h("div", { class: "say say-agent" }, h("span", { class: "who" }, `Agent · ${t.tone || ""} · ${LANGS[t.reply_language] || t.reply_language || ""}`), t.reply)),
      turnLatency(t),
      waterfall(spans, tm, t.latency),
      spanTable(t, spans));
  }

  // Time 0 is when the caller stopped talking. Older turns were recorded from the start of the agent's turn
  // (or the upload), so they're shifted to that clock using the turn's latency breakdown.
  function waterfall(spans, tm, l) {
    if (!spans.length) return null;
    if (l && tm.first_audio_ms != null) {
      const shift = l.total - tm.first_audio_ms;
      const agentAt = (l.steps.end_of_turn || 0) + (l.steps.stt_after_turn || 0);
      if (shift) spans = spans.map((s) => ({ ...s, start_ms: (s.start_ms || 0) + shift }));
      if (agentAt > 0) spans = [{ kind: "wait", name: "End-of-turn wait", start_ms: 0, dur_ms: agentAt,
        input: "From the caller going quiet to the agent starting: silence, turn detection and (on the HTTP path) the upload and any transcription still running." }, ...spans];
      tm = { ...tm, first_audio_ms: l.total, total_ms: (tm.total_ms || 0) + shift };
    }
    const end = Math.max(tm.total_ms || 0, ...spans.map((s) => (s.start_ms || 0) + (s.dur_ms || 0)), 1);
    const step = [250, 500, 1000, 2000, 2500, 5000, 10000].find((s) => end / s <= 5) || Math.ceil(end / 5000) * 1000;
    const max = Math.ceil(end / step) * step;
    const x = (ms) => `${(ms / max) * 100}%`;
    const ticks = [];
    for (let v = 0; v <= max; v += step) ticks.push(h("span", { style: `left:${x(v)}${v === max ? ";transform:translateX(-100%)" : ""}` }, fmtMs(v)));
    const fa = tm.first_audio_ms;
    const ttsN = { n: 0 };
    const rows = [];
    spans.forEach((s) => {
      const k = KIND[s.kind] || { label: s.kind, short: s.kind, color: "#999" };
      const name = s.kind === "wait" || s.kind === "memory" ? k.short : s.kind === "tool" ? s.name : s.kind === "llm" ? `${k.short} ${s.name.replace(/-\d{4}-\d{2}-\d{2}$/, "")}` : s.kind === "tts" ? `${k.short} #${++ttsN.n}${/filler/.test(s.name) ? " filler" : ""}` : k.short;
      const endMs = (s.start_ms || 0) + (s.dur_ms || 0);
      const durRight = endMs / max < 0.8;
      const detail = h("div", { class: "span-detail", hidden: true }, spanDetail(s));
      const row = h("button", {
        class: "wf-row", type: "button", "aria-expanded": "false",
        "aria-label": `${k.label} ${s.name}: ${fmtMs(s.dur_ms)} starting at ${fmtMs(s.start_ms)}`,
        onclick: () => { detail.hidden = !detail.hidden; row.setAttribute("aria-expanded", String(!detail.hidden)); },
        onpointermove: (e) => showTip(e.clientX, e.clientY, s, k),
        onpointerleave: hideTip,
        onfocus: (e) => { const r = e.currentTarget.getBoundingClientRect(); showTip(r.left + 160, r.bottom, s, k); },
        onblur: hideTip,
      },
      h("span", { class: "wf-label" }, h("i", { style: `background:${k.color}` }), name),
      h("span", { class: "wf-track" },
        fa != null ? h("span", { class: "wf-mark", style: `left:${x(fa)}` }) : null,
        h("span", { class: `wf-bar${s.error ? " err" : ""}`, style: `left:${x(s.start_ms || 0)};width:${x(s.dur_ms || 0)};background:${k.color}` }),
        h("span", { class: "wf-dur", style: durRight ? `left:calc(${x(endMs)} + 5px)` : `right:calc(${x(max - (s.start_ms || 0))} + 5px)` }, fmtMs(s.dur_ms))));
      rows.push(row, detail);
    });
    return h("div", { class: "wf" },
      h("div", { class: "wf-axis" }, h("span", {}, ""), h("div", { class: "wf-ticks" }, ticks,
        fa != null ? h("span", { class: "wf-mark", style: `left:${x(fa)};bottom:-2px;top:auto;height:0` }, h("span", { style: "top:-14px" }, "first audio")) : null)),
      h("div", { class: "wf-note muted" }, "0 = the caller stopped talking"),
      rows);
  }

  function spanDetail(s) {
    const kv = (k, v) => (v == null || v === "" ? null : h("div", {}, h("span", { class: "k" }, `${k}: `), typeof v === "string" && v.length > 80 ? h("pre", {}, v) : String(v)));
    const u = s.usage || {};
    return [
      kv("Name", s.name),
      kv("Start", fmtMs(s.start_ms)), kv("Duration", fmtMs(s.dur_ms)),
      s.kind === "llm" ? kv("Time to first token", fmtMs(s.ttft_ms)) : null,
      s.kind === "llm" && s.usage ? kv("Tokens", `${fmtNum(u.input)} in (${fmtNum(u.cached)} cached), ${fmtNum(u.output)} out${u.reasoning ? `, ${fmtNum(u.reasoning)} reasoning` : ""}`) : null,
      kv("Response id", s.response_id),
      s.kind === "tts" ? kv("Language / tone", `${s.language} / ${s.tone}`) : null,
      s.kind === "guardrail" ? kv("Held reply until verdict", s.held ? "yes" : "no (spoken optimistically)") : null,
      kv("Input", s.input),
      kv("Output", typeof s.output === "object" && s.output ? JSON.stringify(s.output, null, 2) : s.output),
      kv("Error", s.error),
    ];
  }

  function spanTable(t, spans) {
    return h("details", { class: "tbl" },
      h("summary", {}, "Span table and agent input"),
      h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, ["Kind", "Name", "Start", "Duration", "Tokens in / cached / out"].map((c, i) => h("th", { class: i >= 2 ? "num" : null }, c)))),
        h("tbody", {}, spans.map((s) => {
          const u = s.usage;
          return h("tr", {},
            h("td", {}, (KIND[s.kind] || {}).label || s.kind), h("td", {}, s.name),
            h("td", { class: "num" }, fmtMs(s.start_ms)), h("td", { class: "num" }, fmtMs(s.dur_ms)),
            h("td", { class: "num" }, u ? `${fmtNum(u.input)} / ${fmtNum(u.cached)} / ${fmtNum(u.output)}` : ""));
        })))),
      t.agent_input ? h("div", { class: "span-detail" }, h("span", { class: "k" }, "Agent input (with tags)"), h("pre", {}, t.agent_input)) : null,
      h("div", { class: "span-detail" }, h("span", { class: "k" }, "Timings"), h("pre", {}, JSON.stringify(t.timings, null, 2))));
  }

  // ------------------------------------------------------------------ tooltip
  const tip = $("tip");
  function showTip(cx, cy, s, k) {
    const u = s.usage;
    tip.replaceChildren(
      h("strong", {}, fmtMs(s.dur_ms)),
      h("span", { class: "t-name" }, `${k.label} · ${s.name}`),
      h("span", {}, `starts at ${fmtMs(s.start_ms)}`),
      s.ttft_ms != null ? h("span", {}, `first token after ${fmtMs(s.ttft_ms)}`) : null,
      u ? h("span", {}, `${fmtNum(u.input)} in (${fmtNum(u.cached)} cached) · ${fmtNum(u.output)} out`) : null,
      s.error ? h("span", { style: "color:var(--critical)" }, s.error) : null,
      h("span", { class: "t-name" }, "Click for input and output"));
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(window.innerWidth - r.width - 8, cx + 14)}px`;
    tip.style.top = `${Math.min(window.innerHeight - r.height - 8, cy + 14)}px`;
  }
  function hideTip() { tip.hidden = true; }
  window.addEventListener("scroll", hideTip, { passive: true });

  // ------------------------------------------------------------------ prompt dialog
  $("promptBtn").addEventListener("click", async () => {
    $("promptText").textContent = "Loading…";
    $("promptDlg").showModal();
    try { $("promptText").textContent = (await api("/api/obs/prompt")).system_prompt; } catch (err) { $("promptText").textContent = err.message; }
  });
  $("promptClose").addEventListener("click", () => $("promptDlg").close());

  window.addEventListener("hashchange", () => { const id = location.hash.slice(1); if (id && (!current || current.id !== id)) select(id); });

  if (token) load(); else showGate();
})();
