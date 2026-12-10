# Credit Card Sales Voice Agent for HDFC Bank

A browser-based, real-time voice agent that sells HDFC Bank credit cards. A customer opens the page, taps the mic and
talks. The agent introduces itself, asks about spending, pitches the best-fit card, handles objections, answers
FAQs, and closes by starting an application or booking a specialist callback. Customers can tap the mic to
interrupt it, in English, Hindi or other major Indian languages.

Every call is traced (each STT, LLM, tool, safety-check and TTS step, with timings and token usage) and, once it
ends, graded by a separate evaluator LLM on sales effectiveness. Both are on the **observability page** at
`/observe`. The speech-to-text, LLM and text-to-speech models can each be switched from the UI (Sarvam or OpenAI for
speech, any of several OpenAI models for the agent), even mid-call.

This README is written for forward-deployed engineers and deployment strategists: what runs where, which vendor
service does what, what it costs in latency, and what to change for a customer deployment.

---

## 1. Architecture at a glance

**In short.** The browser does the listening. It records the mic, decides when the customer has finished talking,
and transcribes during that final pause. The server runs the conversation. The OpenAI Agents SDK streams a
structured reply (`tone`, `language`, `text`) and calls tools for card details, the FAQ and lead capture. The reply
is cut into short clauses, each voiced as soon as it is written, and streamed back as MP3 chunks that play in
order. A safety classifier runs alongside every reply. Everything is traced, and a separate grader LLM scores the
call after it ends, so neither adds delay to a turn. Speech runs on Sarvam (Indian languages and voices), with
OpenAI as a switchable alternative and automatic fallback. All reasoning runs on OpenAI.

```
 BROWSER (static/app.js)                        SERVER (FastAPI, app/)                          VENDORS
 ───────────────────────                        ──────────────────────                          ───────
 mic ─► AudioWorklet ─► 16 kHz PCM
   │  end-of-turn: 1.4 s silence
   │  (+1 s if the words trail off: "and…")
   │
   ├─ 0.35 s into the pause ──── audio ───────►  POST /api/stt ──► models.speech_to_text ───────►  Sarvam saaras:v4
   │  (discarded if they speak again)                                                               (or OpenAI gpt-transcribe)
   │
   └─ pause over ───── transcript ───────────►  POST /api/turn  (NDJSON stream back)
                                                  │
                                                  ├─► agent.respond_stream (OpenAI Agents SDK)
                                                  │     ├─ misuse classifier, in parallel ─────────►  OpenAI gpt-5.6-luna
                                                  │     └─ sales agent, streamed ──────────────────►  OpenAI gpt-5.6-luna
                                                  │           structured {tone, language, text}       (switchable in the UI)
                                                  │           tools: card details, FAQ (BM25),
                                                  │                  start_application, schedule_callback
                                                  │
                                                  ├─► text cut into clauses ─► speech_text.speakable
                                                  │     ("10X" → "ten X") ─► models.text_to_speech ──►  Sarvam bulbul:v4-flash
                                                  │     one call per clause, in parallel                (or OpenAI gpt-4o-mini-tts)
 <audio> queue ◄─── MP3 chunks, in order ──────────┤
 tap mic = stop playback and listen               └─► traces.add_turn (after the audio is sent) ───►  Redis or SQLite

 End call ─────────────────────────────────────►  POST /api/session/end ─► evaluator.evaluate ──────►  OpenAI (grader LLM)
 /observe (admin token) ◄──── traces + evaluations ── GET /api/obs/calls…
```

**Which model does what**

| Job | Model (default) | Alternatives (Settings → Models) | Why this one |
|---|---|---|---|
| Speech-to-text | Sarvam `saaras:v4` | OpenAI `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1` | Built for Indian languages and accents, auto-detects the language, and is the fastest measured (0.25–0.5 s) |
| Sales agent (conversation, tool calls, structured reply) | OpenAI `gpt-5.6-luna`, reasoning `none` | `gpt-5.6-terra` / `sol`, `gpt-5.5`, `gpt-5.4-mini` / `nano`, `gpt-5-mini`, `gpt-4.1`, `gpt-4.1-mini` | Fast first token (~0.3–0.5 s) with reliable tool calls and structured output |
| Safety classifier (illegal-use check, runs in parallel) | OpenAI `gpt-5.6-luna` (`OPENAI_GUARDRAIL_MODEL`) | any OpenAI model | Runs alongside the reply, so its ~2 s doesn't delay the caller |
| Text-to-speech | Sarvam `bulbul:v4-flash` (personas), `bulbul:v3` for other languages | Sarvam `bulbul:v3`; OpenAI `gpt-4o-mini-tts`, `tts-1` | Natural Indian voices in 11 languages, with tone personas; ~0.3 s for a short clause |
| Call evaluation (after the call) | OpenAI `gpt-5.6-luna` at reasoning `medium` (`OPENAI_EVAL_MODEL`) | any OpenAI model, picked per evaluation on `/observe` | Thorough grading; it never runs during a call |
| Fallback if Sarvam fails (out of credits, outage) | OpenAI `gpt-transcribe` and `gpt-4o-mini-tts` | `FALLBACK_STT` / `FALLBACK_TTS` | Keeps calls working; Sarvam is retried after 5 minutes |

Conversation memory is server-side (Redis, or SQLite locally), keyed by a random session id; the browser holds only
the id. One customer turn is 1 STT call, 2 or more LLM calls (the classifier and the agent, plus one per tool round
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
| Agent loop: tool calling, multi-turn memory, structured output, streaming | OpenAI Agents SDK (`openai-agents` 0.26) on the Responses API | `OPENAI_MODEL`, default `gpt-5.6-luna`, reasoning effort `none`, verbosity `low` | `app/agent.py: respond_stream` | `output_type=AgentReply` forces `{tone, language, text}` in that order, so tone and language are known before the text streams. The text is decoded from the partial JSON as it arrives. `max_turns=8` bounds tool loops. The long static prompt (rules + catalog) comes first and per-call details (name, time) last, so OpenAI prompt caching applies. |
| Session memory | `SQLiteSession` | | `data/sessions.db` | One history per call. Swap for Redis/Postgres-backed sessions when running more than one instance. |
| Safety guardrail | Classifier agent run in parallel with the streamed reply | `OPENAI_GUARDRAIL_MODEL` (defaults to `OPENAI_MODEL`), reasoning effort `none`, 6 s timeout | `app/agent.py: _check_misuse, looks_risky` | A full classifier call costs ~2 s against ~0.6 s to the agent's first token, so it doesn't block every reply. Messages matching a risky-words pattern (betting, laundering, fake documents… in English and Hindi) are held until it answers. Others are spoken right away and, if it trips later, the server sends `retract`: the browser stops the audio and the fixed refusal replaces the reply. The system prompt adds a second layer on every reply. |
| Call evaluation | Separate grader agent with a structured `Evaluation` output, run after the call | `OPENAI_EVAL_MODEL` (defaults to `OPENAI_MODEL`), reasoning effort `medium` | `app/evaluator.py` | Never runs during a turn. See §6. |
| Speech (optional) | `audio.transcriptions` / `audio.speech` | STT: `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`. TTS: `gpt-4o-mini-tts` (tone via `instructions`), `tts-1` | `app/models.py` | Selectable per turn in the UI. STT gets a vocabulary prompt (card names, rupees) and the call's language as a hint. Each persona maps to an OpenAI voice (Simran → marin, Ishita → coral, Shubh → cedar; nova/shimmer/onyx on `tts-1`). |
| Tracing | Agents SDK built-in tracing | | OpenAI dashboard → Traces (linked from each turn on `/observe`) | **On by default; traces include prompts and transcripts.** Set `OPENAI_AGENTS_DISABLE_TRACING=1` or `OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA=false` for customers with data-handling constraints. |

### Other dependencies

| Component | Purpose |
|---|---|
| hdfc.bank.in (public pages) | Source of card facts. Fetched live by the `read_hdfc_card_details` tool (6 h in-memory cache), with snapshots in `data/cards/` as fallback. |
| SMTP (e.g. Gmail + App Password) | Emails a 15-minute calendar invite for each booked callback to `SALES_TEAM_EMAIL`. Its title, location and description carry the caller's name and mobile number. Sent in the background so the call isn't held up, and the result is saved on the lead (`email_status`). |
| SQLite | Sessions and leads. |
| FastAPI + Uvicorn | API and static hosting. |

### Switching models

Settings → Models has a dropdown for each model call in a turn. The choice is saved in the browser, sent with every
request and validated against the registry in `app/models.py` (`GET /api/models` lists it). It applies from the next
turn, so models can be compared within one call; each turn's trace records the models it used.

| Call | Options | Default | Measured (this machine, per call) |
|---|---|---|---|
| Speech-to-text | Sarvam `saaras:v4`; OpenAI `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1` | `saaras:v4` | Sarvam 0.3–0.7 s; `gpt-transcribe` ~0.8 s (English) to 1.6 s (Hindi). `gpt-4o-mini-transcribe` and `whisper-1` wrote "$30,000" for "thirty thousand" |
| LLM | `gpt-5.6-luna`, `gpt-5.6-terra`, `gpt-5.6-sol`, `gpt-5.5`, `gpt-5.4-mini`, `gpt-5.4-nano` (reasoning `none`), `gpt-5-mini` (`minimal`), `gpt-4.1`, `gpt-4.1-mini` (no reasoning) | `OPENAI_MODEL` | First token 0.6–1.4 s for all; the evaluator scored `gpt-4.1-mini` noticeably lower on accuracy |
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
agent's name, HDFC Bank credit cards, and the language question. It does not volunteer that it is an AI, but if a
customer sincerely asks whether they are talking to a person or a bot, it answers honestly in one sentence and
carries on; it never claims to be human. Check your local rules on automated sales calls before going live.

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

- **Capture:** an AudioWorklet streams raw mic frames (~21 ms). The browser downsamples to 16 kHz and encodes WAV
  client-side, so there are no codec/MIME surprises across Chrome, Safari and Firefox. Trailing silence is trimmed
  before upload (only 0.3 s is kept).
- **End of turn:** the turn ends after a pause, set in Settings → "Pause before reply": short 0.9 s, normal 1.4 s
  (default) or long 2.2 s. If the words so far trail off ("…and", "um", "because", "और", "लेकिन"), it waits 1 s
  longer, so a pause to think doesn't cut the customer off. Tapping the mic sends at once. A turn is capped at 25 s.
- **Early transcription:** 0.35 s into a pause, the audio so far is sent to `POST /api/stt`. If the customer stays
  quiet, `/api/turn` is sent with that transcript, so STT is already done when the pause ends. If they speak again,
  the request is cancelled and a new one starts at their next pause.
- **Interrupting:** tap the mic while the agent is speaking. Playback stops at once, the mic opens, and the server
  is told how much of the reply was heard (`heard_fraction`), so the agent knows what the customer missed. Voice
  barge-in was removed: on laptop speakers the agent's own voice and room noise triggered it falsely.
- **Numbers in speech:** before TTS, `app/speech_text.py` rewrites English replies so numbers are said as words
  ("10X" → "ten X", "10-digit" → "ten digit", "₹1,50,000" → "one lakh fifty thousand rupees", "5%" → "five
  percent"). Mobile numbers are read digit by digit in groups ("nine eight seven six five, four three two one
  zero"), and reference codes are spelled out. Sarvam otherwise reads "10X" as "one zero X". In other languages,
  "10X" becomes "10 गुना" and the engine reads the numbers. The transcript on screen is unchanged; each TTS span on
  `/observe` shows what was spoken.
- **Network resilience:** each turn has a `turn_id`. The client times out after 30 s of silence from the server and
  retries twice on network errors or 502/503/504. The server deduplicates by `turn_id`, so a retry never runs the
  agent twice.
- **Hands-free:** after the agent finishes, the mic reopens automatically.
- **Tuning knobs:** the constants at the top of `static/app.js` (`PAUSES`, `TRAIL_MS`, `TRAILING`, `SPEC_MS`,
  `TAIL_KEEP_MS`).

---

## 5. Latency budget (measured locally, India → vendor APIs)

What the caller feels is the time from when they stop talking to the first audio of the reply.

| Stage | Typical | Notes |
|---|---|---|
| Pause before the turn ends | 1.4 s (0.9–2.2 s by setting) | Deliberate, so a pause to think isn't cut off |
| STT | ~0–0.1 s after the pause | Runs during the pause. Sarvam takes 0.25–0.5 s and OpenAI `gpt-transcribe` 1–1.5 s, both hidden |
| Agent to first clause | 0.8–1.3 s | Streamed. A tool call adds 2–3 s, covered by a spoken filler ("One moment, let me check that.") |
| TTS, first clause | Sarvam ~0.3 s; OpenAI ~1–1.2 s | The first clip is cut at the first comma: Sarvam takes ~0.3 s for 4 words against ~1.2 s for 25 |
| **End of the pause to first audio** | **~1.5–2 s on Sarvam; ~2.5 s on OpenAI TTS** | |

**What was done for latency, and why:**
- **Early STT:** transcription moved inside the end-of-turn pause (§4). It was added after the pause before, which
  cost 0.3–0.5 s on Sarvam and 1–2 s on OpenAI STT.
- **Short first clip:** TTS time grows with text length. Audio now starts after the first clause instead of the
  first sentence, and later sentences are voiced in parallel while it plays.
- **Trimmed uploads:** trailing silence is cut before upload, which means less to send and transcribe.
- **No needless lookups:** the agent answers pitches, fees, waivers and eligibility from the catalog in its prompt.
  A lookup tool call costs ~2.5 s.
- **Classifier in parallel:** it used to gate every reply, at 2–4.6 s. Now it runs alongside (§2).
- **Reasoning effort `none`:** the default effort added 1–3 s per call.
- **Streaming end to end:** text, then a TTS call per clause, then NDJSON to the browser, then a playback queue.
- **Cache-friendly prompt:** the long static prefix comes first, so OpenAI prompt caching applies.
- **Measured and left alone:** TCP+TLS setup to OpenAI and Sarvam is ~25–40 ms, and Sarvam TTS options (sample
  rate, preprocessing) make no measurable difference.

**Next levers:**
1. Host near the APIs and the callers: on Vercel, set the function region to Mumbai (`bom1`).
2. Sarvam streaming TTS (`POST /text-to-speech/stream`, first byte ~0.38 s against ~0.6–0.8 s for a whole clip).
   Using it needs progressive MP3 playback in the browser (MediaSource), which older iPhones don't support.
3. Sarvam streaming STT (WebSocket), to transcribe while the caller is still talking. Vercel functions can't hold
   WebSockets, so this needs a different host.

---

## 6. Observability and call evaluation

Open `/observe` (also linked as **Observe** in the agent's header). It asks for `ADMIN_TOKEN`, because traces hold
transcripts and customer details.

- **Summary tiles:** calls, lead conversion rate (applications and callbacks over calls with a conversation),
  average sales score, median and p90 time to first audio, hot leads.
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
| `OPENAI_MODEL` | `gpt-5.6-luna` | Default sales agent model (the UI can pick another) |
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
| `SARVAM_TTS_MODEL` | `bulbul:v4-flash` | Set `bulbul:v3` to disable persona styles |
| `SARVAM_DEFAULT_VOICE` | `simran` | `simran`, `ishita` or `shubh` |
| `SARVAM_TTS_PACE_SCALE` | `1.0` | Global speed multiplier on top of tone pacing |
| `FALLBACK_STT` / `FALLBACK_TTS` | `openai/gpt-transcribe` / `openai/gpt-4o-mini-tts` | Used when Sarvam fails (out of credits, auth, outage). The OpenAI voices are told to use an Indian accent but sound less Indian than Sarvam's; the UI shows a note while the backup voice is in use. Set to an empty value to turn the fallback off |
| `FALLBACK_SECONDS` | `300` | How long to skip a failed provider before trying it again |
| `SALES_TEAM_EMAIL` | `raunak95@gmail.com` | Callback invite recipient |
| `CALLBACK_MINUTES` | `15` | Length of the callback slot in the calendar invite |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_FROM` | Gmail, 587 | For Gmail: `SMTP_USER` is the Gmail address and `SMTP_PASSWORD` is a 16-character App Password (Google Account → Security → App passwords; needs 2-Step Verification). Without both, callbacks are saved but not emailed, and the lead's `email_status` names the missing setting. Check with `python scripts/test_invite.py` |
| `ADMIN_TOKEN` | — | Any secret string; protects `/observe` and `GET /api/leads?token=…`. Use a long random value in production |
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
| `POST` | `/api/session` | `{voice, stt, llm, tts}` | `session_id`, greeting text + MP3 (cached per voice) |
| `POST` | `/api/stt` | multipart: `session_id`, `audio`, `language`, `stt` | `{transcript, language, stt_ms, model}`. Early transcription during the pause |
| `POST` | `/api/turn` | multipart: `session_id`, then either `audio` or `transcript` + `transcript_language` (from `/api/stt`), plus `voice`, `interrupted`, `heard_fraction`, `language` (optional STT hint), `turn_id` (idempotency), `stt`, `llm`, `tts` (optional model ids), `pause_ms`, `stt_ms`, `stt_wait_ms` (browser timings, for traces) | NDJSON stream, one event per line (below) |
| `POST` | `/api/text` | `{session_id, text, language, voice, interrupted, heard_fraction, turn_id, llm, tts}` | same stream (typed fallback; still answered by voice) |
| `POST` | `/api/session/end` | `{session_id}` | marks the call ended and grades it (the UI doesn't wait) |
| `GET` | `/api/obs/calls` | header `X-Admin-Token` | call summaries, model options, evaluation criteria |
| `GET` | `/api/obs/calls/{id}` | header `X-Admin-Token` | full call: turns with spans, evaluation |
| `POST` | `/api/obs/calls/{id}/evaluate` | `{model}`, header `X-Admin-Token` | re-grade the call |
| `GET` | `/api/obs/prompt` | header `X-Admin-Token` | the live system prompt |
| `GET` | `/api/leads?token=` | | captured applications and callbacks |

Turn events: `transcript` {transcript, language} → `reply_start` {tone, language} → `text` {text} (deltas) and
`audio` {seq, text, audio: base64 MP3} (one per sentence; a filler may come first) → `done` {reply, tone,
reply_language, guardrail_blocked, timings}. Also `empty` (no speech), `retract` (the classifier flagged a reply
already being spoken: drop its audio and text) and `error` {detail}. Each turn runs as a server-side job keyed by
`turn_id`. A retried request replays the events instead of running the agent twice, and the turn still completes
and is saved if the browser disconnects.

Per-turn timings are logged server-side (`turn … {stt_ms, agent_first_ms, agent_ms, first_audio_ms, total_ms, pause_ms, stt_early_ms, stt_wait_ms}`) and shown per turn on `/observe`.
The UI shows "Replied in X s" (end of the caller's turn to first audio), with the server breakdown on hover.

---

## 9. Run locally

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
cp .env.example .env          # fill OPENAI_API_KEY and SARVAM_API_KEY
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. The mic requires `localhost` or HTTPS. `--reload` watches code, not `.env`: restart
after changing environment variables.

---

## 10. Deploy

**Render (Blueprint, included):** push to GitHub → Render → New → Blueprint → select the repo (`render.yaml`) → set
`OPENAI_API_KEY`, `SARVAM_API_KEY`, `SMTP_USER`, `SMTP_PASSWORD` → open the `https://…onrender.com` URL.

**Vercel:** works with zero config (FastAPI is detected), but Vercel runs serverless instances with a read-only code
bundle. Without Redis the app falls back to SQLite in `/tmp`, which is per-instance and wiped on cold start: calls
can lose memory mid-conversation, and leads disappear. For a reliable deployment:
1. Vercel → Storage / Marketplace → add a Redis database (e.g. Upstash or Redis Cloud) and connect it to the project.
   It injects `REDIS_URL` or `KV_URL`; either works.
2. Add `OPENAI_API_KEY`, `SARVAM_API_KEY` (and SMTP vars) as **Secret** variables. Make sure no `SARVAM_TTS_MODEL=bulbul:v3`
   is left over, or expressive voices are disabled.
3. Redeploy, then check `GET /api/health`: `"storage": "redis"`. Redis also holds call traces: without it, `/observe`
   only sees the calls that happened to hit the instance serving the page.

**Any container host** (Cloud Run, Azure Container Apps, ECS, Fly.io, Railway): `docker build -t card-agent . &&
docker run -p 8000:8000 --env-file .env card-agent`. The container honours `$PORT`.

**Production checklist:**

- [ ] HTTPS (required for the mic)
- [ ] Persistent volume for `DATA_DIR`, or set `REDIS_URL` before scaling past one instance (mandatory on serverless)
- [ ] Set a long random `ADMIN_TOKEN` (it guards `/observe`, which shows transcripts and customer details); put `/observe` and `/api/leads` behind SSO, or replace it with a CRM push (Salesforce/LeadSquared webhook in `leads.py`)
- [ ] Rate limiting per IP/session (public page that spends API credits); consider CAPTCHA or OTP before long calls
- [ ] Decide tracing and data-retention policy (OpenAI traces, SQLite transcripts); add a retention job
- [ ] Data-residency review: audio goes to Sarvam (India), text to OpenAI
- [ ] Legal sign-off on not opening with an AI disclosure (and the honest-if-asked rule), on recording/consent language, and on the persona's sales tactics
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
| `app/main.py` | FastAPI routes, per-turn orchestration and timing |
| `static/index.html`, `app.js`, `style.css` | Voice UI: AudioWorklet capture, WAV encoding, end-of-turn detection, early STT, tap-to-interrupt, visualizer, voice, pause and model pickers |
| `static/observe.*` | Observability page: calls, evaluations, turn timelines |
| `data/catalog.json` | Curated summary of 20 consumer cards (fees, waivers, benefits, eligibility) |
| `data/cards/*.txt` | Snapshots of each card page |
| `data/faq.json` | Sample FAQ knowledge base |
| `scripts/build_kb.py` | Re-scrape card pages |

## 12. Known limitations

- STT is batch, but it runs during the end-of-turn pause, so it rarely adds delay. Streaming STT would need a WebSocket host (§5).
- The classifier runs optimistically for messages without risky words. If it flags one of those, the caller may hear
  the first words of the agent's reply before the refusal replaces it. The agent's own prompt also refuses illegal
  use, so that reply is usually a refusal too.
- End-of-turn detection is energy-based, with a word-based extension when the words trail off. A neural VAD or
  turn-detection model (e.g. Silero in the browser) would cut pauses more precisely. Interrupting is tap-only by design.
- On Vercel without `REDIS_URL`, conversation memory lives in each instance's `/tmp`. A turn routed to a different
  or recycled instance loses the conversation so far. Set `REDIS_URL` for any shared deployment.
- v4-flash personas exist only for some languages. Tamil, Telugu, Bengali and others use `bulbul:v3` with the same
  speaker name and prosody-only tone.
- Some generic FAQ figures (late-fee slabs, cash-withdrawal fee, point validity) are illustrative sample data.
- Demo, not an official HDFC Bank service. Card data comes from public pages on hdfc.bank.in (scraped December 2026).
