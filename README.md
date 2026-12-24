# Credit Card Sales Voice Agent for HDFC Bank

A browser-based, real-time voice agent that sells HDFC Bank credit cards. A customer opens the page, taps the mic and
talks. The agent introduces itself, asks about spending, pitches the best-fit card, handles objections, answers
FAQs, and closes by starting an application or booking a specialist callback, in English, Hindi or other major Indian
languages. Voice runs over LiveKit (WebRTC): customers just talk, and can interrupt by talking over the agent or
tapping the mic.

Every call is traced (each STT, LLM, tool, safety-check and TTS step, with timings and token usage) and, once it
ends, graded by a separate evaluator LLM on sales effectiveness. Both are on the **observability page** at
`/observe`. The speech-to-text, LLM and text-to-speech models can each be switched from the UI (Sarvam or OpenAI for
speech, any of several OpenAI models for the agent), per call.

This README is written for forward-deployed engineers and deployment strategists: what runs where, which vendor
service does what, what it costs in latency, and what to change for a customer deployment. How it got here, with dates
and measured results, is in the [change history](#13-change-history-and-results).

**Result so far:** the typical (median) live reply went from **6.5 s to 1.9 s**, measured from the moment the caller
stops talking to the first audio of the reply. The latest figure comes from one 11-turn call.

---

## 1. Architecture at a glance

**In short.** The browser joins a LiveKit room over WebRTC and publishes the microphone, with the browser's echo
cancellation and noise suppression. A LiveKit Agents worker (`app/voice_worker.py`) joins the same room and runs the
call: Silero voice-activity detection and LiveKit's multilingual turn-detector model decide when the caller has
finished, the caller's speech is transcribed by Sarvam's streaming STT as they talk, and the caller can interrupt
at any time. The worker plugs our own
pieces into LiveKit's pipeline. The sales agent is the OpenAI Agents SDK with tools, streaming a structured reply
(`tone`, `language`, `text`). Speech goes through our model registry (Sarvam, with OpenAI as fallback). The reply is
cut into clauses, each voiced as soon as it is written, and streamed back to the caller as audio with a live
transcript. A safety classifier runs alongside every reply. Every turn is traced, and a separate grader LLM scores
the call after it ends, so neither adds delay. The FastAPI app serves the page, creates a room and token for each
call, and hosts `/observe`.

![One turn, stage by stage, with measured latency. The blue stages are where most of the wait comes from.](docs/architecture.svg)

The detailed flow:

```
 BROWSER (static/call.js)          LIVEKIT SERVER           VOICE WORKER (app/voice_worker.py)               VENDORS
 ────────────────────────          ──────────────           ───────────────────────────────────              ───────
 Start call ─► POST /api/livekit/session (FastAPI): room + caller token, worker dispatched with voice/models
 join room (WebRTC) ◄────────────► room ◄─────────────────►  AgentSession
 mic, echo-cancelled ─────────────► audio ────────────────►   Silero VAD (0.3 s silence ends a segment)
                                                              ├─► Sarvam saaras:v4 streaming STT (WebSocket, audio sent while the caller talks,
                                                              │   flushed when the VAD hears them stop); fallback: CardSTT, each segment after
                                                              │   it ends ─► models.speech_to_text ─► Sarvam REST (or OpenAI gpt-transcribe)
                                                              ├─► turn detector (multilingual model, local):
                                                              │     reply after 0.5 s if the words sound finished,
                                                              │     up to 3 s if they trail off ("and…", "मतलब…")
                                                              ├─► SalesAgent.llm_node ─► agent.respond_stream ─────►  OpenAI gpt-6-luna
                                                              │     misuse classifier in parallel                   (Agents SDK, tools,
                                                              │     tools: card details, FAQ (BM25),                 memory in Redis/SQLite)
                                                              │            start_application, schedule_callback
                                                              ├─► SalesAgent.tts_node: clause by clause,
                                                              │     speech_text.speakable ─► models.text_to_speech ─►  Sarvam bulbul:v4-flash
                                                              │                                                     (or OpenAI gpt-4o-mini-tts)
 speaker ◄───────────────────────── audio ◄────────────────── ┤
 live transcript ◄───────────────── lk.transcription ◄─────── ┤
 talk over it / tap mic ─ RPC ────► "interrupt" ───────────►  └─► traces.add_turn (after the reply is spoken) ──►  Redis or SQLite

 End call ─► POST /api/session/end (FastAPI) ─► evaluator.evaluate ──────────────────────────────────────────────►  OpenAI (grader LLM)
 /observe (admin token) ◄── traces + evaluations ── GET /api/obs/calls…
```

LiveKit is required. Without it (no `LIVEKIT_URL`), the page says calls aren't set up instead of offering one. An
earlier HTTP pipeline (browser-side endpointing, audio uploads, MP3 clips streamed back) was removed; its old calls
still show on `/observe` under the "HTTP (older calls)" filter.

**Which model does what**

| Job | Model (default) | Alternatives (Settings → Models) | Why this one |
|---|---|---|---|
| Speech-to-text | Sarvam `saaras:v4` | OpenAI `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1` | Built for Indian languages and accents, auto-detects the language, and is the fastest measured (0.25–0.5 s) |
| Sales agent (conversation, tool calls, structured reply) | OpenAI `gpt-6-luna`, reasoning `none` | `gpt-5.6-luna` / `terra` / `sol`, `gpt-5.5`, `gpt-5.4-mini` / `nano`, `gpt-5-mini`, `gpt-4.1`, `gpt-4.1-mini` | Fast first token (~0.3–0.5 s) with reliable tool calls and structured output |
| Safety classifier (illegal-use check, runs in parallel) | OpenAI `gpt-6-luna` (`OPENAI_GUARDRAIL_MODEL`) | any OpenAI model | One streamed YES/NO word (~0.5 s), run alongside the reply |
| Text-to-speech | Sarvam `bulbul:v4-flash` (personas), `bulbul:v3` for other languages | Sarvam `bulbul:v3`; OpenAI `gpt-4o-mini-tts`, `tts-1` | Natural Indian voices in 11 languages, with tone personas; ~0.3 s for a short clause |
| Call evaluation (after the call) | OpenAI `gpt-6-luna` at reasoning `medium` (`OPENAI_EVAL_MODEL`) | any OpenAI model, picked per evaluation on `/observe` | Thorough grading; it never runs during a call |
| Fallback if Sarvam fails (out of credits, outage) | OpenAI `gpt-transcribe` and `gpt-4o-mini-tts` | `FALLBACK_STT` / `FALLBACK_TTS` | Keeps calls working; Sarvam is retried after 5 minutes |

Conversation memory is server-side (Redis, or SQLite locally), keyed by the session id, which is also the LiveKit
room name; the browser holds only the id and its room token. One customer turn is 1 STT call, 2 or more LLM calls (the classifier and the agent, plus one per tool round
trip) and 1 TTS call per clause.

---

## 2. Vendor services used

### Sarvam AI (speech)

| Capability | Endpoint | Model / settings | Where in code | Notes |
|---|---|---|---|---|
| Speech-to-text | `POST https://api.sarvam.ai/speech-to-text` (multipart) | `saaras:v4`, `mode=transcribe`, `language_code=unknown` (auto-detect) | `app/sarvam.py: speech_to_text` | REST limit: audio under 30 s (the UI caps a turn at 25 s). Returns `transcript` and `language_code`, which drive the reply language. The MIME type must match Sarvam's allow-list exactly (`audio/webm` works, `audio/webm;codecs=opus` gets a 400), so the code normalises it. The UI sends 16 kHz PCM WAV. |
| Text-to-speech | `POST https://api.sarvam.ai/text-to-speech` (JSON) | `bulbul:v4-flash` (personas) for en-IN and hi-IN; `bulbul:v3` for other languages and as a fallback | `app/sarvam.py: text_to_speech` | Max 2,500 chars per request (the code chunks at 1,500). MP3 at 24 kHz. `enable_preprocessing=true` normalises numbers and English words. |
| Auth | header `api-subscription-key` | | `SARVAM_API_KEY` | |

**Voices and expressiveness.** Bulbul has no emotion tags or SSML. Expressiveness comes from two levers, both used here:

1. **Persona style.** v4-flash speaker IDs are `<name>_<lang>_<style>` (e.g. `simran_en_sales`, `simran_hi_social_excited`,
   `shubh_hi_customer`). The agent returns a `tone` with each reply (`excited | warm | empathetic | neutral | serious`).
   `app/sarvam.py: VOICES` maps each voice + language + tone to a persona of the **same speaker name**, so the caller
   hears one person whose energy changes rather than a different voice.
2. **Prosody.** `PROSODY` maps tone to `pace`, `pitch`, `loudness` and `temperature` (higher temperature = more expressive).

Three voices ship by default and can be picked in the UI: **Simran** (female, energetic, default), **Ishita** (female,
friendly) and **Shubh** (male, confident). The agent's name and its Hindi grammatical gender follow the voice. To add a
voice, add an entry to `VOICES` with personas from Sarvam's voice catalog (200+ v4-flash personas;
https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/voices) and a `v3` speaker with the same name for fallback.

### OpenAI (reasoning and agent loop)

| Capability | Used via | Model | Where in code | Notes |
|---|---|---|---|---|
| Agent loop: tool calling, multi-turn memory, structured output, streaming | OpenAI Agents SDK (`openai-agents` 0.26) on the Responses API | `OPENAI_MODEL`, default `gpt-6-luna`, reasoning effort `none`, verbosity `low` | `app/agent.py: respond_stream` | `output_type=AgentReply` forces `{tone, language, text}` in that order, so tone and language are known before the text streams. The text is decoded from the partial JSON as it arrives. `max_turns=8` bounds tool loops. The long static prompt (rules + catalog) comes first and per-call details (name, time) last, so OpenAI prompt caching applies. |
| Session memory | `SQLiteSession` | | `data/sessions.db` | One history per call. Swap for Redis/Postgres-backed sessions when running more than one instance. |
| Safety guardrail | One-word YES/NO classifier, streamed, run in parallel with the reply | `OPENAI_GUARDRAIL_MODEL` (defaults to `OPENAI_MODEL`), reasoning effort `none`, 6 s timeout | `app/agent.py: _check_misuse, looks_risky` | It answers in ~0.5 s (it stops at its one-word verdict), but still doesn't block every reply. Messages matching a risky-words pattern (betting, laundering, fake documents… in English and Hindi) are held until it answers. Others are spoken right away and, if it trips later, the server sends `retract`: the browser stops the audio and the fixed refusal replaces the reply. The system prompt adds a second layer on every reply. |
| Call evaluation | Separate grader agent with a structured `Evaluation` output, run after the call | `OPENAI_EVAL_MODEL` (defaults to `OPENAI_MODEL`), reasoning effort `medium` | `app/evaluator.py` | Never runs during a turn. See §6. |
| Speech (optional) | `audio.transcriptions` / `audio.speech` | STT: `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`. TTS: `gpt-4o-mini-tts` (tone via `instructions`), `tts-1` | `app/models.py` | Selectable per turn in the UI. STT gets a vocabulary prompt (card names, rupees) and the call's language as a hint. Each persona maps to an OpenAI voice (Simran → marin, Ishita → coral, Shubh → cedar; nova/shimmer/onyx on `tts-1`). |
| Tracing | Agents SDK built-in tracing | | OpenAI dashboard → Traces (linked from each turn on `/observe`) | **On by default; traces include prompts and transcripts.** Set `OPENAI_AGENTS_DISABLE_TRACING=1` or `OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA=false` for customers with data-handling constraints. |

### Other dependencies

| Component | Purpose |
|---|---|
| hdfc.bank.in (public pages) | Source of card facts. The `read_hdfc_card_details` tool reads saved snapshots in `data/cards/`; `KB_LIVE_FETCH=1` fetches the live pages instead (6 h in-memory cache). There is no web search. |
| SMTP (e.g. Gmail + App Password) | Emails a 15-minute calendar invite for each booked callback to `SALES_TEAM_EMAIL`. Its title, location and description carry the caller's name and mobile number. Sent in the background so the call isn't held up, and the result is saved on the lead (`email_status`). |
| LiveKit (server + Agents 1.9) | Real-time voice transport (WebRTC), voice-activity detection (Silero), end-of-turn detection (multilingual turn-detector model, runs locally in the worker), interruptions, transcript streaming. Local: `livekit-server --dev`; production: LiveKit Cloud or self-hosted. |
| SQLite | Sessions and leads. |
| FastAPI + Uvicorn | API and static hosting. |

### Switching models

Settings → Models has a dropdown for each model call in a turn. The choice is saved in the browser, sent with every
request and validated against the registry in `app/models.py` (`GET /api/models` lists it). It applies from the next
turn, so models can be compared within one call; each turn's trace records the models it used.

| Call | Options | Default | Measured (this machine, per call) |
|---|---|---|---|
| Speech-to-text | Sarvam `saaras:v4`; OpenAI `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1` | `saaras:v4` | Sarvam 0.3–0.7 s; `gpt-transcribe` ~0.8 s (English) to 1.6 s (Hindi). `gpt-4o-mini-transcribe` and `whisper-1` wrote "$30,000" for "thirty thousand" |
| LLM | `gpt-6-luna`, `gpt-5.6-luna`, `gpt-5.6-terra`, `gpt-5.6-sol`, `gpt-5.5`, `gpt-5.4-mini`, `gpt-5.4-nano` (reasoning `none`), `gpt-5-mini` (`minimal`), `gpt-4.1`, `gpt-4.1-mini` (no reasoning) | `OPENAI_MODEL` | First token 0.6–1.4 s for all; the evaluator scored `gpt-4.1-mini` noticeably lower on accuracy |
| Text-to-speech | Sarvam `bulbul:v4-flash`, `bulbul:v3`; OpenAI `gpt-4o-mini-tts`, `tts-1` | `bulbul:v4-flash` | Sarvam 0.3–0.8 s per sentence; OpenAI 1–2 s per sentence (so first audio is ~1 s later) |

Each model runs at the lowest reasoning effort it accepts, because voice needs a fast first word. To add a model,
add a line to `LLMS`, `STTS` or `TTSS` in `app/models.py`.

---

## 3. Conversation design

**Persona and sales method** (`app/agent.py: SYSTEM_PROMPT`): a consultative relationship manager measured on
sign-ups. After the language choice it follows a fixed method: the spending question first, asked directly with no sales
preamble, at most ONE follow-up question, then ONE card opened with that
card's hook (a one-line headline benefit stored per card in `data/catalog.json`) and priced in rupees per year
against the fee, an opinion check-in, objection handling
(acknowledge → clarify → respond → confirm → ask again, two angles before a softer step), a close that offers a
choice of two next steps (apply now or a specialist callback), and a callback attempt before letting an interested
customer go. Customers who already hold a top HDFC card are not up-sold blindly: the agent looks for the one category
a co-brand card wins, or offers a review call. It is bounded by explicit anti-mis-selling rules: no fabricated
offers or deadlines, no hidden fees, no pushing an ill-fitting card, and a firm "no" is respected.

**Voice and introduction.** The agent speaks like a polished, well-educated banker: polite, succinct (usually under
25 words a turn, 40 at most) and free of filler. Every call opens with a fixed greeting (`agent.greeting`): the
agent's name, HDFC Bank credit cards, and the language question. The opening says it is HDFC Bank's AI card specialist
(RBI's December 2026 AI guidance, para 149, asks for customers to be told). If a customer asks whether they are talking
to a person or a bot, it answers honestly in one sentence and carries on; it never claims to be human. Check your
local rules on automated sales calls before going live.

**Scenarios covered:**

| Scenario | How |
|---|---|
| Pitch based on needs and profile | Spending question first, at most one follow-up, then one card led by its hook, with a yearly rupee value net of fee; the income bar is stated if income is unknown |
| Features, fees, rewards, eligibility | Curated catalog in the prompt (`data/catalog.json`, 20 cards) + live `read_hdfc_card_details` for detail |
| Objections | Playbook for fee, existing card, debt fear, fraud, low score, paperwork, "let me think", competitor |
| Capture interest | `start_application` (name, mobile, city, employment, income → reference `APP-…`) or `schedule_callback` (slot validation Mon–Sat 10:00–19:00 IST → reference `CB-…`, emailed invite) |
| FAQ | `search_faq`: BM25 over `data/faq.json` (31 sample Q&As) + the FAQ sections of every card page |
| Guardrails | Illegal-use classifier, no secrets (card no., CVV, OTP, PIN), no investment/tax advice, AI honesty |
| Language | The greeting (English, plus one Hindi line) asks which language to use. The agent then locks to that language and returns it in `AgentReply.language`, which drives TTS. The client sends it back as the STT `language_code`, so short answers like a city name are recognised in the right language |
| Interruptions | The UI sends `interrupted=true` and `heard_fraction`; the agent is told the customer missed the rest of its last reply. A stray one-word interruption that doesn't fit the question ("No." when asked for a name) is treated as possible noise and checked, not taken as a refusal |

---

## 4. Voice UX and interruptions

- **Transport:** the browser (`static/call.js`, using the LiveKit JS client) joins the call's room and publishes the
  mic with echo cancellation, noise suppression and auto gain. The agent's audio plays from a WebRTC track, and the
  transcript arrives on LiveKit's `lk.transcription` text streams, in step with the voice.
- **End of turn:** the caller's audio streams to Sarvam's streaming STT while they talk. When Silero VAD hears 0.3 s
  of silence, the worker flushes the stream, and the final transcript arrives ~0.5 s after they stopped (measured
  0.47–0.51 s, against 0.49–0.59 s for transcribing each segment after the VAD cut it; `STT_STREAMING=0` switches
  back to that). If the stream fails, the batch STT takes over for the rest of the call.
  LiveKit's multilingual turn-detector model then reads the transcript so far. If the words sound finished, the agent
  replies after 0.5 s; if they trail off ("…and", "because", "मतलब"), it waits up to 3 s. Settings → "Pause before
  reply" sets these to 0.4/2 s (short), 0.5/3 s (normal) or 1/4.5 s (long). A turn split by a pause reaches the
  agent whole.
- **Interrupting:** talk over the agent (0.6 s of speech counts as an interruption), or tap the mic. A tap sends an
  `interrupt` RPC to the worker; in tests the agent stopped within 0.05 s. Echo cancellation keeps the agent's own
  voice from interrupting it, which is why the earlier HTTP version had to drop voice barge-in. The agent is told
  how much of its last reply the caller heard. If a reply is dropped because the caller kept talking, the agent run
  is cancelled and the caller's words are removed from memory, so the next turn doesn't see them twice.
- **Numbers in speech:** before TTS, `app/speech_text.py` rewrites English replies so numbers are said as words
  ("10X" → "ten X", "₹1,50,000" → "one lakh fifty thousand rupees", "5%" → "five percent"). Mobile numbers are read
  digit by digit in groups, and reference codes are spelled out. The transcript on screen is unchanged; each TTS
  span on `/observe` shows what was spoken.
- **Typing:** the text box sends to the agent over the `lk.chat` topic and the agent answers aloud. If the mic is
  blocked, the call continues by text.
- **Warm-up:** while the 12-second greeting plays, the worker runs one throwaway agent turn, so the caller's first
  turn doesn't pay for cold connections and an uncached prompt (3.9 s → 1.0 s to the agent's first words).

---

## 5. Latency budget

What the caller feels is the time from when they stop talking to the first audio of the reply. Measured on a live call on
24 December 2026 (11 spoken turns, worker on LiveKit Cloud in Mumbai, `gpt-6-luna`, Sarvam speech):

| Stage | Average | Notes |
|---|---|---|
| End of turn | 0.75 s | From the caller going quiet to the agent starting: streamed transcript (~0.5 s), then the turn detector decides. Up to 3 s when the words trail off |
| Agent to first words | 0.8 s | Streamed. 0.4–0.9 s without a lookup; 1.7–1.8 s with one, before the "one moment" fix below |
| TTS, first clip | 0.4 s | The first clip is cut at the first comma |
| **End of speech to first audio** | **2.0 s (median 1.9 s, slowest 3.0 s)** | The two slowest replies were the two that used a tool |
| Safety check (in parallel) | 0.35 s | Runs alongside the reply, so it isn't part of the total |

**What was done for latency, and why:**
- **Turn detection by model, not just silence:** replies come sooner when the words sound finished, and wait
  longer when they trail off.
- **Warm-up during the greeting:** see §4. It cut the first turn from ~7 s to ~3 s.
- **No buffering before TTS:** LiveKit's default markdown filter held text back (the "one moment" filler started
  1.2 s late), so it is off; replies are plain spoken text.
- **Streaming STT:** the caller's audio goes to Sarvam while they talk, and the stream is flushed the moment the
  VAD hears them stop, so the transcript is ready ~0.5 s later, inside the end-of-turn wait (§4).
- **Short first clip:** TTS time grows with text length. Audio now starts after the first clause instead of the
  first sentence, and later sentences are voiced in parallel while it plays.
- **No needless lookups:** the agent answers pitches, fees, waivers and eligibility from the catalog in its prompt.
  A lookup tool call costs ~2.5 s.
- **Classifier in parallel:** it used to gate every reply, at 2–4.6 s. Now it runs alongside (§2), and answers in one
  streamed word (~0.35 s, was ~2.4 s).
- **No message IDs in the history:** with them, OpenAI looked up its stored copy of every earlier message before it
  started (~0.8 s to start responding, against ~0.3 s without).
- **Last piece voiced at once:** OpenAI closes a response ~1.1 s after its last word. The last piece of a reply, and the
  "one moment" line before a lookup, no longer wait for that.
- **Worker in Mumbai:** close to the callers and to Sarvam, and always running, so there are no cold starts mid-call.
- **Reused Redis connections:** the app used to open a new one every turn.
- **Reasoning effort `none`:** the default effort added 1–3 s per call.
- **Streaming end to end:** audio in over WebRTC, streamed STT, streamed agent text, a TTS call per clause, and audio
  out over WebRTC as soon as the first clip is ready.
- **Cache-friendly prompt:** the long static prefix comes first, so OpenAI prompt caching applies.
- **Measured and left alone:** TCP+TLS setup to OpenAI and Sarvam is ~25–40 ms, and Sarvam TTS options (sample
  rate, preprocessing) make no measurable difference.

**Next levers:**
1. End-of-turn wait (0.75 s), now about as long as the agent step. LiveKit preemptive generation would start the reply
   before the turn is final. It is off because a speculative run would write to the agent's memory; it needs the
   memory write moved to the end of the turn.
2. Sarvam streaming TTS (first byte ~0.38 s against ~0.6–0.8 s for a whole clip). LiveKit plays PCM frames as they
   arrive, so this needs no browser support.
3. The full answer after a lookup, which still takes two LLM calls.

---

## 6. Observability and call evaluation

Open `/observe` (also linked as **Observe** in the agent's header). It asks for `ADMIN_TOKEN`, because traces hold
transcripts and customer details.

- **Summary tiles:** calls, lead conversion rate (applications and callbacks over calls with a conversation),
  average sales score, median and p90 reply time (end of the caller's speech to first audio), hot leads.
- **Show calls from:** a date-and-time picker with Last 15 min / Last hour / Today / All time presets above the
  summary. It filters the KPIs, the latency panel and the calls list, and is remembered in the browser.
- **Reply time** everywhere (the caller's screen, each turn, the KPIs) is measured from the moment the caller stopped
  talking (or sent a typed message) to the first audio of the reply. Each turn's timeline starts at that moment,
  with the end-of-turn wait as its first bar.
- **Latency by step:** every turn's reply time (end of the caller's speech to the first audio) split into the steps
  it waited on: end-of-turn wait, transcription still running after the turn (older HTTP-pipeline calls only), agent to first
  words (LLM, lookups, waiting for the first clause), first clip voiced, and hand-off to playback. The steps add up
  to the reply time. The panel shows the average split, a table with average, median, p90 and share per step, the
  supporting work that overlaps them (STT duration, LLM first token, safety check, lookups, TTS per clip), and a
  column per recent turn (click one to open its call). Filters: voice path (LiveKit or HTTP), spoken or typed turns,
  and with or without a lookup. Each call also shows its own average split, and each turn its own bar. Both voice
  paths are mapped onto the same steps by `traces.latency`, which also works on turns recorded before it existed.
- **Calls list:** outcome, sales score, turns, duration, language and LLM, with filters and search.
- **Sales evaluation tab:** overall score, outcome, lead temperature, conversion likelihood, card pitched versus
  best-fit card, a customer profile, a scorecard, strengths, top improvements, missed opportunities, compliance flags,
  and turn-by-turn coaching with a better reply for each.
- **Turns & traces tab:** every turn's transcript and reply with a timeline of its spans (speech-to-text, safety check,
  each LLM call with time to first token and token usage including cache hits, tool calls with arguments and
  results, each TTS chunk) and the first-audio mark. Click a span for its input and output; a table view and the
  exact agent input (with tags) sit under each turn, and **OpenAI trace ↗** opens the SDK trace for that turn.
- **Prompt:** shows the live system prompt.

**How tracing stays off the hot path.** `agent.respond_stream` collects spans from the SDK's stream events as they
happen (no extra API calls). `main._run_turn` adds STT and TTS spans and writes the turn with `traces.add_turn` only
after the `done` event has been sent, so the caller never waits on it, and a storage error is logged, never raised.
Storage follows conversation memory: Redis when `REDIS_URL` is set (keys `cardagent:obs:*`, 30-day TTL), else
`DATA_DIR/traces.db`.

**Evaluation.** When the caller taps **End call** (or closes the tab, via `sendBeacon`), the browser fires
`POST /api/session/end` without waiting for it. The server grades the call inside that request, so it also completes
on serverless hosts, and it never competes with a live turn. The page also grades calls that ended without that
signal once they have been idle for 10 minutes, and **Re-evaluate** reruns with any listed model. The grader
(`app/evaluator.py`) reads the transcript, every tool call and result, the leads captured, and the same catalog and
FAQ the agent uses, so it can flag inaccurate claims. It scores 1–5 (or n/a when the call gave no chance) on:

| Criterion | Core |
|---|---|
| Pitching a card based on the customer's needs and profile | ✓ |
| Explaining features, fees, rewards and eligibility | ✓ |
| Handling common objections | ✓ |
| Capturing interest and details to start an application or schedule a callback | ✓ |
| Answering questions from the FAQ knowledge base on the bank's card products | ✓ |
| Discovery of needs, building and holding interest, asking for the commitment, honesty and compliance, voice conversation quality | |

The overall score (0–100) is weighted to conversion, and compliance problems cap it at 50. A two-turn call takes about
15 s to grade; a full call 20–40 s.

---

## 7. Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | Required |
| `SARVAM_API_KEY` | — | Required |
| `OPENAI_MODEL` | `gpt-6-luna` | Default sales agent model (the UI can pick another) |
| `DEFAULT_STT` / `DEFAULT_TTS` | `sarvam/saaras:v4` / `sarvam/bulbul:v4-flash` | Default speech models, as ids from `GET /api/models` (e.g. `openai/gpt-transcribe`) |
| `OPENAI_EVAL_MODEL` | = `OPENAI_MODEL` | Call evaluator model |
| `OPENAI_EVAL_REASONING_EFFORT` | `medium` | Evaluator reasoning effort |
| `EVAL_TIMEOUT_SECONDS` | `120` | Evaluator timeout |
| `TRACE_TTL_SECONDS` | `2592000` | Expiry for call traces in Redis (30 days) |
| `OPENAI_GUARDRAIL_MODEL` | = `OPENAI_MODEL` | Misuse classifier model |
| `OPENAI_REASONING_EFFORT` | `none` | Sales agent reasoning effort (`none`, `low`, `medium`…). Higher is slower to first word |
| `OPENAI_GUARDRAIL_REASONING_EFFORT` | `none` | Classifier reasoning effort |
| `GUARDRAIL_TIMEOUT_SECONDS` | `6` | Classifier timeout; on timeout it fails open (the prompt's guardrails still apply) |
| `KB_LIVE_FETCH` | `0` | `1` = fetch card pages live from hdfc.bank.in during calls (slower) instead of the bundled snapshot |
| `SARVAM_STT_MODEL` | `saaras:v4` | |
| `STT_STREAMING` | `1` | LiveKit worker: stream audio to Sarvam's streaming STT while the caller talks. `0` = transcribe each speech segment after it ends |
| `SARVAM_TTS_MODEL` | `bulbul:v4-flash` | Set `bulbul:v3` to disable persona styles |
| `SARVAM_DEFAULT_VOICE` | `simran` | `simran`, `ishita` or `shubh` |
| `SARVAM_TTS_PACE_SCALE` | `1.0` | Global speed multiplier on top of tone pacing |
| `FALLBACK_STT` / `FALLBACK_TTS` | `openai/gpt-transcribe` / `openai/gpt-4o-mini-tts` | Used when Sarvam fails (out of credits, auth, outage). The OpenAI voices are told to use an Indian accent but sound less Indian than Sarvam's; the UI shows a note while the backup voice is in use. Set to an empty value to turn the fallback off |
| `FALLBACK_SECONDS` | `300` | How long to skip a failed provider before trying it again |
| `SALES_TEAM_EMAIL` | `raunak95@gmail.com` | Callback invite recipient |
| `CALLBACK_MINUTES` | `15` | Length of the callback slot in the calendar invite |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_FROM` | Gmail, 587 | For Gmail: `SMTP_USER` is the Gmail address and `SMTP_PASSWORD` is a 16-character App Password (Google Account → Security → App passwords; needs 2-Step Verification). Without both, callbacks are saved but not emailed, and the lead's `email_status` names the missing setting. Check with `python scripts/test_invite.py` |
| `ADMIN_TOKEN` | — | Any secret string; protects `/observe` and `GET /api/leads?token=…`. Use a long random value in production |
| `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | — | LiveKit server and credentials, used by the web app (tokens) and the worker. Locally `ws://localhost:7880`, `devkey`, `secret` (the `livekit-server --dev` defaults). Required: without them the page says calls are unavailable |
| `LIVEKIT_PUBLIC_URL` | = `LIVEKIT_URL` | The URL browsers connect to, if it differs from the one the servers use |
| `LIVEKIT_AGENT_NAME` | `card-agent` | Name the worker registers under; the web app dispatches calls to it |
| `REDIS_URL` (or `KV_URL`) | — | Store conversation memory and leads in Redis. **Required on Vercel / any multi-instance host** |
| `SESSION_TTL_SECONDS` | `604800` | Expiry for Redis conversation memory (7 days) |
| `DATA_DIR` | `./data` (`/tmp/cc-sales-agent` on Vercel) | SQLite location when Redis isn't configured (mount a volume in production) |
| `OPENAI_AGENTS_DISABLE_TRACING` | `false` | Set `1` to stop sending traces to OpenAI |

---

## 8. API

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/api/health` | | models in use |
| `GET` | `/api/voices` | | available voices |
| `GET` | `/api/models` | | STT, LLM and TTS options with defaults |
| `POST` | `/api/livekit/session` | `{voice, pause, stt, llm, tts}` | `{session_id, url, token, agent_name}`: a LiveKit room for the call and a token to join it; the voice worker is dispatched into the room with the chosen voice and models |
| `POST` | `/api/session/end` | `{session_id}` | marks the call ended and grades it (the UI doesn't wait) |
| `GET` | `/api/obs/calls` | header `X-Admin-Token` | call summaries, model options, evaluation criteria |
| `GET` | `/api/obs/calls/{id}` | header `X-Admin-Token` | full call: turns with spans and a per-step `latency` breakdown, evaluation |
| `GET` | `/api/obs/latency?limit=200` | header `X-Admin-Token` | per-step latency of every turn in the most recent calls (the page averages it) |
| `POST` | `/api/obs/calls/{id}/evaluate` | `{model}`, header `X-Admin-Token` | re-grade the call |
| `GET` | `/api/obs/prompt` | header `X-Admin-Token` | the live system prompt |
| `GET` | `/api/leads?token=` | | captured applications and callbacks |

The conversation itself has no HTTP API: audio, typed messages (`lk.chat` topic), transcripts
(`lk.transcription`), the interrupt RPC and the participant attributes `call.language` and `call.reply_ms` all travel
over the LiveKit room.

---

## 9. Run locally

Three processes: the LiveKit server, the web app and the voice worker.

```bash
brew install livekit                       # LiveKit server (Linux: curl -sSL https://get.livekit.io | bash)
uv venv --python 3.12 .venv && uv pip install -r requirements-worker.txt
.venv/bin/python -m livekit.agents download-files   # the turn-detector and VAD models, once
cp .env.example .env                       # fill OPENAI_API_KEY and SARVAM_API_KEY; LIVEKIT_* are set for local dev
```

Then, in three terminals:

```bash
livekit-server --dev
```

```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
```

```bash
.venv/bin/python -m livekit.agents start app/voice_worker.py --dev
```

Open http://localhost:8000. The mic requires `localhost` or HTTPS. Restart after changing `.env`. To test a whole
call without a mic, run a scripted caller (it speaks each line, prints the transcript and the delay to each reply;
a line starting with `!` interrupts the previous reply):

```bash
APP_URL=http://127.0.0.1:8000 .venv/bin/python scripts/livekit_call_test.py "English please." "Mostly Swiggy, about eight thousand a month." "!Wait, mostly Amazon actually."
```

All three processes are needed; without LiveKit the page loads but can't place a call.

---

## 10. Deploy

Three parts, all required:
1. **LiveKit server:** create a LiveKit Cloud project (or self-host `livekit-server`). Its URL, API key and secret
   go into `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` for both services below.
2. **Web app** (FastAPI): any host, Vercel included. It only serves the page, issues room tokens and hosts `/observe`.
3. **Voice worker:** a long-running process, which serverless can't host. The `Dockerfile`'s default command runs it
   (`python -m livekit.agents start app/voice_worker.py`). LiveKit Cloud's agent hosting is the simplest (below);
   `render.yaml` also defines it as a Render background worker, and Fly or a VM work too. It needs `requirements-worker.txt` (LiveKit Agents, Silero, the turn
   detector), and the image downloads the models at build time.

Set `REDIS_URL` on both the web app and the worker: they are separate processes, and memory, traces and leads must be
shared between them.

**Voice worker on LiveKit Cloud (what the live site uses):** LiveKit Cloud builds the `Dockerfile` (its default
command is the worker), runs it in the chosen region, keeps it up, and injects `LIVEKIT_URL`, `LIVEKIT_API_KEY` and
`LIVEKIT_API_SECRET` itself. Use `ap-south` (Mumbai): it sits next to Sarvam and Indian callers.
1. Install the CLI and log in (opens the browser; pick the project): `brew install livekit-cli`, then `lk cloud auth`.
2. Copy `.env.worker.example` to `.env.worker` and fill it in: `OPENAI_API_KEY`, `SARVAM_API_KEY`, the same
   `REDIS_URL` as the web app, and SMTP settings for callback invites. It is git-ignored and never part of the build.
3. From the repo root: `lk agent create --region ap-south --secrets-file .env.worker --skip-sdk-check`.
   (`--skip-sdk-check`: the CLI looks for `livekit-agents` only in `requirements.txt`/`pyproject.toml`, but the
   worker's packages are in `requirements-worker.txt` so Vercel's web app stays small; the image installs them.) This registers the agent,
   writes `livekit.toml` (commit it; it holds no secrets), builds the image remotely and starts it. The build takes a
   few minutes (it downloads the turn-detector model; the limit is 10 minutes).
4. Check it: `lk agent status` and `lk agent logs` should show `registered worker` for `card-agent`.
5. Later code changes: `lk agent deploy --skip-sdk-check`. Changed secrets: update them on the agent in the LiveKit Cloud dashboard, or see `lk agent --help` for the secrets command.

The web app needs the same project's `LIVEKIT_URL` (`wss://<project>.livekit.cloud`), `LIVEKIT_API_KEY` and
`LIVEKIT_API_SECRET`. If no worker is connected, the page ends the call after 20 s with "the voice agent isn't
running right now".

**Render (Blueprint, included):** push to GitHub → Render → New → Blueprint → select the repo (`render.yaml`) → set
`OPENAI_API_KEY`, `SARVAM_API_KEY`, `SMTP_USER`, `SMTP_PASSWORD` → open the `https://…onrender.com` URL.

**Vercel (web app only):** the FastAPI app deploys with zero config, but the voice worker must run elsewhere (Render
worker, Fly, a VM, LiveKit Cloud agents). Vercel runs serverless instances with a read-only code bundle. Without Redis
the app falls back to SQLite in `/tmp`, which is per-instance and wiped on cold start, and the worker couldn't see
it anyway. So:
1. Vercel → Storage / Marketplace → add a Redis database (e.g. Upstash or Redis Cloud) and connect it to the project.
   It injects `REDIS_URL` or `KV_URL`; either works.
2. Add `OPENAI_API_KEY`, `SARVAM_API_KEY` (and SMTP vars) as **Secret** variables. Make sure no `SARVAM_TTS_MODEL=bulbul:v3`
   is left over, or expressive voices are disabled.
3. Redeploy, then check `GET /api/health`: `"storage": "redis"`. Redis also holds call traces: without it, `/observe`
   only sees the calls that happened to hit the instance serving the page.

**Any container host** (Cloud Run, Azure Container Apps, ECS, Fly.io, Railway): `docker build -t card-agent . &&
docker run -p 8000:8000 --env-file .env card-agent` for the web app (it honours `$PORT`), and the same image with
`python -m livekit.agents start app/voice_worker.py` as the command for the worker.

**Production checklist:**

- [ ] HTTPS (required for the mic)
- [ ] Persistent volume for `DATA_DIR`, or set `REDIS_URL` before scaling past one instance (mandatory on serverless)
- [ ] Set a long random `ADMIN_TOKEN` (it guards `/observe`, which shows transcripts and customer details); put `/observe` and `/api/leads` behind SSO, or replace it with a CRM push (Salesforce/LeadSquared webhook in `leads.py`)
- [ ] Rate limiting per IP/session (public page that spends API credits); consider CAPTCHA or OTP before long calls
- [ ] Decide tracing and data-retention policy (OpenAI traces; call traces kept 30 days and conversation memory 7 days in Redis; leads have no expiry)
- [ ] Data-residency review: audio goes to Sarvam (India), text to OpenAI
- [ ] Legal sign-off on the wording of the opening AI disclosure, on recording/consent language, and on the persona's sales tactics
  against the bank's mis-selling policies (RBI fair-practices code)
- [ ] Refresh card data on a schedule (`scripts/build_kb.py`) and re-curate `data/catalog.json`

---

## 11. Repository map

| Path | What it is |
|---|---|
| `app/agent.py` | Persona and system prompt, greeting, tools, parallel misuse classifier, streamed `{tone, language, text}` reply |
| `app/models.py` | Model registry (STT, LLM, TTS), per-model settings, OpenAI speech clients, Sarvam → OpenAI fallback |
| `app/speech_text.py` | Rewrites reply text for the voice: numbers as words, phone numbers digit by digit, codes spelled out |
| `app/traces.py` | Call and turn traces for `/observe` (Redis or SQLite) |
| `app/evaluator.py` | Post-call sales evaluation: criteria, structured output, grader prompt |
| `app/sarvam.py` | Sarvam STT/TTS clients, voice profiles, tone → persona + prosody mapping, v3 fallback |
| `app/kb.py` | Card catalog, live/snapshot card pages, FAQ search (BM25) |
| `app/hdfc_scraper.py` | Fetches and cleans hdfc.bank.in card pages |
| `app/storage.py` | Picks Redis (`REDIS_URL`) or SQLite for conversation memory and leads |
| `app/leads.py` | Lead storage (Redis or SQLite), application emails and 15-minute callback invites over SMTP |
| `scripts/test_invite.py` | Sends one sample callback invite to check the SMTP settings |
| `app/voice_worker.py` | LiveKit voice worker: Silero VAD, turn detector, interruptions; plugs the agent, the STT/TTS registry and traces into LiveKit's pipeline |
| `app/voice.py` | Clause-by-clause TTS chunking, voice personas, filler phrases |
| `app/main.py` | FastAPI routes: the page, LiveKit room tokens, call end and grading, leads, observability |
| `static/index.html`, `call.js`, `style.css` | Voice UI over LiveKit: joins the room, live transcript, interrupt, visualizer, voice, pause and model pickers |
| `static/vendor/livekit-client-2.26.3.umd.js` | LiveKit browser client (from npm `livekit-client`) |
| `scripts/livekit_call_test.py` | Scripted caller for end-to-end LiveKit tests: speaks lines, reports transcripts and reply latency |
| `requirements-worker.txt` | Extra dependencies for the voice worker |
| `static/observe.*` | Observability page: calls, evaluations, turn timelines |
| `data/catalog.json` | Curated summary of 20 consumer cards (fees, waivers, benefits, eligibility) |
| `data/cards/*.txt` | Snapshots of each card page |
| `data/faq.json` | Sample FAQ knowledge base |
| `scripts/build_kb.py` | Re-scrape card pages |

## 12. Known limitations

- Voice needs LiveKit (a server or LiveKit Cloud project) and the worker process; there is no browser-only fallback.
- There is no fallback LLM: if OpenAI fails (expired key, outage), the agent can't reply.
- Sarvam's streaming STT sends no partial transcripts, so the turn detector only sees text once the caller pauses.
- The classifier runs optimistically for messages without risky words. If it flags one of those, the caller may hear
  the first words of the agent's reply before the refusal replaces it. The agent's own prompt also refuses illegal
  use, so that reply is usually a refusal too.
- The voice worker holds per-call state in memory, so a call can't move between worker processes mid-call (LiveKit
  keeps a room on one worker). The scripted test caller is the end-to-end check; there is no automated test suite.
- Without `REDIS_URL`, memory, traces and leads are SQLite files local to each process, so the web app and the worker
  only share them when they run on the same machine. Set `REDIS_URL` for any real deployment.
- v4-flash personas exist only for some languages. Tamil, Telugu, Bengali and others use `bulbul:v3` with the same
  speaker name and prosody-only tone.
- HDFC's own Regalia Gold page gives two values for a point redeemed against the statement (up to ₹0.20 and up to
  ₹0.15), so the agent may quote either. The saved INFINIA page has no rate for flights.
- The call grader uses the same model as the agent by default, so it isn't an independent check.
- Some generic FAQ figures (late-fee slabs, cash-withdrawal fee, point validity) are illustrative sample data.
- Demo, not an official HDFC Bank service. Card data comes from public pages on hdfc.bank.in (scraped December 2026).

---

## 13. Change history and results

All dates are 2026, India time. "Live" means measured on real calls to the deployed app; "test" means scripted or
repeated runs from a laptop. Reply time runs from the caller going quiet to the first audio of the reply.

### Reply time, version by version

| When | Version | Reply time | How it was measured |
|---|---|---|---|
| 10 Dec, 01:24 | First pipeline: record, transcribe, answer, speak | ~5–9 s (8–12 s for the agent alone with a lookup) | Test |
| 10 Dec, 12:22 | Streaming, safety check in parallel | ~2.5–3.5 s | Test |
| 23 Dec | The same HTTP pipeline on Vercel | **6.5 s** median; one reply took 31 s | Live |
| 24 Dec, 01:05 | LiveKit worker in Mumbai | **3.2 s** median, 3.4 s average, 6.3 s slowest | Live, 4 calls, 55 turns |
| 24 Dec, 14:19 | Agent-step fixes and `gpt-6-luna` | **1.9 s** median, 2.0 s average, 3.0 s slowest | Live, 1 call, 11 turns |

The last row is a single call, so treat it as an early result.

### Iterations

| Date | What changed | Why | Result |
|---|---|---|---|
| **10 Dec** (`d4e2961`, `20589ba`) | First voice agent: Sarvam speech, OpenAI agent with tools, sales persona, three voices, interruptions | Prove the sales conversation works in Indian languages | Working end to end |
| **10 Dec** (`7a734e1`) | Memory and leads moved to Redis when deployed | Vercel's disk is temporary, so calls lost their history | Conversations survive between requests |
| **10 Dec** (`806f68f`) | Noise-aware interruption detection, language lock, safe retries | Background noise cut the agent off | Steady noise is rejected; a retried turn never runs twice |
| **10 Dec** (`659e9d1`) | Streamed replies, speech sentence by sentence, parallel safety check, saved card pages instead of live fetches | The safety check alone held up every reply by 2–4.6 s | 8–12 s → ~2.5–3.5 s (test) |
| **10 Dec** (`b19faf9`) | `/observe`: traces, timings and token use for every step, plus an LLM grader for each call | Find problems from evidence | The later latency fixes came from these traces |
| **10 Dec** (`eb9a164`, `2558b00`, `7bb376a`) | Shorter turns, spend question first, one card led by its key benefit, spoken numbers, voice test scripts | Early calls were too long and asked too much before pitching | Replies usually under 25 words |
| **10 Dec** (`cae9183`) | Calendar invites for booked callbacks | Give the sales team something to act on | 15-minute invite with the caller's details (needs SMTP settings) |
| **10 Dec** (`365fd7c`) | Voice moved to LiveKit (WebRTC) with Silero VAD and a turn-detector model | Browser-side silence detection was fragile | Natural interruptions; first turn ~7 s → ~3 s with warm-up (test) |
| **23–24 Dec** (`caddaa6`, `d212bcb`, `dd15a29`) | Latency by step on `/observe`, streaming speech-to-text, old HTTP pipeline removed, Redis connections reused | A live reply took 31 s; 27 s of it was waiting on Vercel, most likely a cold start | One voice path, and reply time measured from when the caller stops talking |
| **24 Dec** (`1a82913`, `1ee696f`) | Voice worker hosted on LiveKit Cloud in Mumbai | Vercel can't run a long-lived worker, and the app ran far from callers | 6.5 s → 3.1–3.2 s median (live) |
| **24 Dec** (`44f6ef3`) | Message IDs removed from the history; one-word safety check; `gpt-6-luna`; tokens and cost per session on `/observe` | OpenAI was looking up every past message; the safety check waited for a written reason | OpenAI starts in ~0.3 s, was ~0.8 s (test); safety check 2.4 s → 0.35 s (live), 24 of 24 test messages still correct |
| **24 Dec** (`9dcaa85`) | The last piece of each reply is voiced as soon as it is written | It waited ~1.1 s for OpenAI to close the response, which hit short replies hardest | Single-piece replies: 4.0 s median → 1.5–1.9 s (live, 9 and 3 replies) |
| **24 Dec** (`9071a8e`) | The greeting says it is HDFC Bank's AI card specialist | RBI's AI guidance of 10 December 2026 (para 149) asks for customers to be told | Every call discloses AI in its first sentence |
| **24 Dec** (tested, not yet live) | "One moment, let me check that" plays as soon as the agent picks a tool | It also waited for OpenAI to close the response | 1.6 s → 0.4 s to the line (test, 8 lookups each); the full answer still takes ~2.1 s |
| **24 Dec** (tested, not yet live) | Card lookups always include the full table of what a point is worth | The lookup dropped HDFC's ₹1 line for Millennia, so the agent sometimes said 30 paise | 28 of 28 repeat answers correct, in English and Hindi (test) |

### What we learned

- **Measure before fixing.** The safety check looked like the bottleneck at 2.4 s, but it runs alongside the reply and
  never delayed the start in 55 live turns. The real waits were hidden around the model call.
- **Local numbers hide deployment problems.** The version that took ~2.5–3.5 s on a laptop took 6.5 s live.
- **Wrong answers can come from the lookup, not the model.** The Millennia error was fixed by giving the agent the full
  rate table, not by adding a prompt rule.
- **Disclosure changed twice.** The first version opened by saying it was an AI. It was removed on 10 December for a
  smoother opening and restored on 24 December after reading RBI's guidance. Its effect on conversion hasn't been
  measured.
