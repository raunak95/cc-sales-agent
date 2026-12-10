# Credit Card Sales Voice Agent for HDFC Bank

A browser-based, real-time voice agent that sells HDFC Bank credit cards. A customer opens the page, taps the mic and
talks. The agent discloses that it is an AI, discovers needs, pitches the best-fit card, handles objections, answers
FAQs, and closes by starting an application or booking a specialist callback. Customers can talk over the agent to
interrupt it, in English, Hindi or other major Indian languages.

This README is written for forward-deployed engineers and deployment strategists: what runs where, which vendor
service does what, what it costs in latency, and what to change for a customer deployment.

---

## 1. Architecture at a glance

```
 Browser (static/)                          FastAPI server (app/)                       Vendors
 ───────────────────                        ─────────────────────                       ───────
 AudioWorklet mic capture ──16 kHz WAV──►  POST /api/turn
   · silence endpointing                     │
   · voice barge-in + 0.8 s pre-roll         ├─► sarvam.speech_to_text ──────────────►  Sarvam STT  (saaras:v4)
   · echo-aware threshold                    │      transcript + language
                                             ├─► agent.respond  (OpenAI Agents SDK)
                                             │      ├─ input guardrail (parallel) ────►  OpenAI Responses API
                                             │      ├─ sales agent loop ──────────────►  OpenAI Responses API
                                             │      │    tools: read_hdfc_card_details ─► hdfc.bank.in (live, cached)
                                             │      │           search_faq             ─► local BM25 over FAQ JSON
                                             │      │           start_application      ─► SQLite leads
                                             │      │           schedule_callback      ─► SQLite + .ics email (SMTP)
                                             │      └─ structured reply {tone, text}
                                             └─► sarvam.text_to_speech ──────────────►  Sarvam TTS  (bulbul:v4-flash,
 <audio> playback + visualizer ◄─MP3 b64──       voice + tone → persona + prosody                   bulbul:v3 fallback)
```

One customer turn = **1 STT call + 2 or more LLM calls (guardrail + agent, plus one per tool round trip) + 1 TTS call**.
Conversation memory is server-side (SQLite, keyed by a random session id); the browser holds only the session id.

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
| Agent loop: tool calling, multi-turn memory, structured output | OpenAI Agents SDK (`openai-agents` 0.26) on the Responses API | `OPENAI_MODEL`, default `gpt-5.6-luna` (the SDK's default fast model) | `app/agent.py: sales_agent` | `output_type=AgentReply` forces `{tone, text}`. `max_turns=8` bounds tool loops. Instructions are rebuilt every turn (current IST time, persona name, card catalog). |
| Session memory | `SQLiteSession` | | `data/sessions.db` | One history per call. Swap for Redis/Postgres-backed sessions when running more than one instance. |
| Safety guardrail | `@input_guardrail` + classifier agent | `OPENAI_GUARDRAIL_MODEL` (defaults to `OPENAI_MODEL`) | `app/agent.py: misuse_guardrail` | Runs in parallel with the main agent. On a trip, the turn is replaced with a fixed refusal. The system prompt adds a second layer. |
| Tracing | Agents SDK built-in tracing | | OpenAI dashboard → Traces | **On by default; traces include prompts and transcripts.** Set `OPENAI_AGENTS_DISABLE_TRACING=1` or `OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA=false` for customers with data-handling constraints. |

### Other dependencies

| Component | Purpose |
|---|---|
| hdfc.bank.in (public pages) | Source of card facts. Fetched live by the `read_hdfc_card_details` tool (6 h in-memory cache), with snapshots in `data/cards/` as fallback. |
| SMTP (e.g. Gmail + App Password) | Emails a 30-minute `.ics` invite for each booked callback to `SALES_TEAM_EMAIL`. |
| SQLite | Sessions and leads. |
| FastAPI + Uvicorn | API and static hosting. |

---

## 3. Conversation design

**Persona** (`app/agent.py: SYSTEM_PROMPT`): a target-driven, top-performing card salesperson measured only on
sign-ups. It quantifies value, trial-closes early, handles objections from two angles before falling back to a
callback, and always asks for the application. It is bounded by explicit anti-mis-selling rules: no fabricated
offers or deadlines, no hidden fees, no pushing an ill-fitting card, and a firm "no" is respected.

**Mandatory AI disclosure.** Every call opens with a fixed greeting (`agent.greeting`) that states the caller is
talking to an AI, not a human. It is seeded into session memory so the agent never re-introduces itself. If asked
"are you human?" mid-call, the agent must say it is an AI.

**Scenarios covered:**

| Scenario | How |
|---|---|
| Pitch based on needs and profile | 2–3 discovery questions, then one card with a rupee value estimate; eligibility checked against income and age first |
| Features, fees, rewards, eligibility | Curated catalog in the prompt (`data/catalog.json`, 20 cards) + live `read_hdfc_card_details` for detail |
| Objections | Playbook for fee, existing card, debt fear, fraud, low score, paperwork, "let me think", competitor |
| Capture interest | `start_application` (name, mobile, city, employment, income → reference `APP-…`) or `schedule_callback` (slot validation Mon–Sat 10:00–19:00 IST → reference `CB-…`, emailed invite) |
| FAQ | `search_faq`: BM25 over `data/faq.json` (31 sample Q&As) + the FAQ sections of every card page |
| Guardrails | Illegal-use classifier, no secrets (card no., CVV, OTP, PIN), no investment/tax advice, AI honesty |
| Language | The greeting (English, plus one Hindi line) asks which language to use. The agent then locks to that language and returns it in `AgentReply.language`, which drives TTS. The client sends it back as the STT `language_code`, so short answers like a city name are recognised in the right language |
| Interruptions | The UI sends `interrupted=true` and `heard_fraction`; the agent is told the customer missed the rest of its last reply. A stray one-word interruption that doesn't fit the question ("No." when asked for a name) is treated as possible noise and checked, not taken as a refusal |

---

## 4. Voice UX and barge-in

- **Capture:** an AudioWorklet streams raw mic frames (~21 ms). The browser downsamples to 16 kHz and encodes WAV
  client-side, so there are no codec/MIME surprises across Chrome, Safari and Firefox.
- **Endpointing:** a turn ends after 1.0 s of silence (adaptive noise floor), or after 25 s.
- **Barge-in:** while the agent is speaking, the mic stays open. Detection runs on a band-passed copy of the mic
  signal (250 Hz to 3.8 kHz, which drops fan rumble, hum and hiss). At the start of each reply the client measures
  how much of the agent's own audio leaks into the mic (`echoGain`). A frame counts as speech only if it is louder
  than `max(minLevel, floorMul×noise floor, echoMul×echoGain×playback level)` **and** speech-like: spectral flatness
  under 0.5, since steady noise has a flat spectrum. It must be sustained for `minMs`. The noise floor keeps adapting
  during the agent's pauses. On trigger it stops playback and records with 0.8 s of pre-roll. If what follows is only
  a blip (cough, door), playback resumes where it stopped and nothing is sent. Tapping the mic always interrupts.
- **Interrupt sensitivity** (header select, saved per browser): `off`, `low` (noisy room: 650 ms, 6× floor),
  `medium` (default: 450 ms, 4.5× floor), `high` (quiet room: 300 ms, 3.5× floor). The presets are `PRESETS` in `static/app.js`.
- **Network resilience:** each turn has a `turn_id`. The client times out after 45 s and retries twice on network
  errors or 502/503/504. The server deduplicates by `turn_id`, so a retry never runs the agent twice.
- **Hands-free:** after the agent finishes, the mic reopens automatically.
- **Tuning knobs:** the constants at the top of `static/app.js` (`SILENCE_MS`, `PRESETS`, `FLATNESS_MAX`, `BARGE_GRACE_MS`, `PREROLL_MS`).
  Headphones give the most reliable barge-in. On loud laptop speakers or in noisy rooms, use the `low` preset.

---

## 5. Latency budget (measured locally, India → vendor APIs)

| Stage | Typical | Notes |
|---|---|---|
| Endpointing (silence wait) | 1.0 s | `SILENCE_MS` |
| Sarvam STT | 0.35–0.8 s | Occasional multi-second outliers |
| Agent (guardrail ‖ LLM) | 3–6 s | 8–12 s when it calls a tool (live page fetch + second LLM call) |
| Sarvam TTS (v4-flash) | 0.3–3 s | Grows with reply length; v3 was slower in our tests |
| **Mouth-to-ear** | **~5–9 s** | |

**Levers, in order of impact:**
1. Stream the LLM output and send sentences to TTS as they complete (Agents SDK `Runner.run_streamed` + Sarvam TTS
   WebSocket `wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash`). Cuts time to first audio to about 1.5–2.5 s.
2. Sarvam streaming STT (WebSocket) to remove the upload and transcription step after endpointing.
3. Keep replies short (the prompt enforces ≤45 words), and pre-warm the card cache at startup.
4. Use a smaller, cheaper guardrail model (it already runs in parallel, so it mainly affects cost).

---

## 6. Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | Required |
| `SARVAM_API_KEY` | — | Required |
| `OPENAI_MODEL` | `gpt-5.6-luna` | Sales agent model |
| `OPENAI_GUARDRAIL_MODEL` | = `OPENAI_MODEL` | Misuse classifier model |
| `SARVAM_STT_MODEL` | `saaras:v4` | |
| `SARVAM_TTS_MODEL` | `bulbul:v4-flash` | Set `bulbul:v3` to disable persona styles |
| `SARVAM_DEFAULT_VOICE` | `simran` | `simran`, `ishita` or `shubh` |
| `SARVAM_TTS_PACE_SCALE` | `1.0` | Global speed multiplier on top of tone pacing |
| `SALES_TEAM_EMAIL` | `raunak95@gmail.com` | Callback invite recipient |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_FROM` | Gmail, 587 | Without SMTP, callbacks are saved but not emailed |
| `ADMIN_TOKEN` | — | Any secret string; protects `GET /api/leads?token=…` |
| `REDIS_URL` (or `KV_URL`) | — | Store conversation memory and leads in Redis. **Required on Vercel / any multi-instance host** |
| `SESSION_TTL_SECONDS` | `604800` | Expiry for Redis conversation memory (7 days) |
| `DATA_DIR` | `./data` (`/tmp/cc-sales-agent` on Vercel) | SQLite location when Redis isn't configured (mount a volume in production) |
| `OPENAI_AGENTS_DISABLE_TRACING` | `false` | Set `1` to stop sending traces to OpenAI |

---

## 7. API

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/api/health` | | models in use |
| `GET` | `/api/voices` | | available voices |
| `POST` | `/api/session` | `{voice}` | `session_id`, AI-disclosure greeting text + MP3 (cached per voice) |
| `POST` | `/api/turn` | multipart: `session_id`, `audio`, `voice`, `interrupted`, `heard_fraction`, `language` (optional STT hint), `turn_id` (idempotency) | `transcript`, `language`, `reply`, `tone`, `audio`, `timings`, `guardrail_blocked` |
| `POST` | `/api/text` | `{session_id, text, language, voice, interrupted, heard_fraction, turn_id}` | same as `/api/turn` (typed fallback; still answered by voice) |
| `GET` | `/api/leads?token=` | | captured applications and callbacks |

Per-turn timings are logged server-side (`turn … tone=… interrupted=… {stt_ms, agent_ms, tts_ms}`) and shown under
each reply in the UI, which is useful for latency demos.

---

## 8. Run locally

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
cp .env.example .env          # fill OPENAI_API_KEY and SARVAM_API_KEY
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. The mic requires `localhost` or HTTPS. `--reload` watches code, not `.env`: restart
after changing environment variables.

---

## 9. Deploy

**Render (Blueprint, included):** push to GitHub → Render → New → Blueprint → select the repo (`render.yaml`) → set
`OPENAI_API_KEY`, `SARVAM_API_KEY`, `SMTP_USER`, `SMTP_PASSWORD` → open the `https://…onrender.com` URL.

**Vercel:** works with zero config (FastAPI is detected), but Vercel runs serverless instances with a read-only code
bundle. Without Redis the app falls back to SQLite in `/tmp`, which is per-instance and wiped on cold start: calls
can lose memory mid-conversation, and leads disappear. For a reliable deployment:
1. Vercel → Storage / Marketplace → add a Redis database (e.g. Upstash or Redis Cloud) and connect it to the project.
   It injects `REDIS_URL` or `KV_URL`; either works.
2. Add `OPENAI_API_KEY`, `SARVAM_API_KEY` (and SMTP vars) as **Secret** variables. Make sure no `SARVAM_TTS_MODEL=bulbul:v3`
   is left over, or expressive voices are disabled.
3. Redeploy, then check `GET /api/health`: `"storage": "redis"`.

**Any container host** (Cloud Run, Azure Container Apps, ECS, Fly.io, Railway): `docker build -t card-agent . &&
docker run -p 8000:8000 --env-file .env card-agent`. The container honours `$PORT`.

**Production checklist:**

- [ ] HTTPS (required for the mic)
- [ ] Persistent volume for `DATA_DIR`, or set `REDIS_URL` before scaling past one instance (mandatory on serverless)
- [ ] Set `ADMIN_TOKEN`; put `/api/leads` behind SSO, or replace it with a CRM push (Salesforce/LeadSquared webhook in `leads.py`)
- [ ] Rate limiting per IP/session (public page that spends API credits); consider CAPTCHA or OTP before long calls
- [ ] Decide tracing and data-retention policy (OpenAI traces, SQLite transcripts); add a retention job
- [ ] Data-residency review: audio goes to Sarvam (India), text to OpenAI
- [ ] Legal sign-off on the AI disclosure wording, on recording/consent language, and on the persona's sales tactics
  against the bank's mis-selling policies (RBI fair-practices code)
- [ ] Refresh card data on a schedule (`scripts/build_kb.py`) and re-curate `data/catalog.json`

---

## 10. Repository map

| Path | What it is |
|---|---|
| `app/agent.py` | Persona and system prompt, AI-disclosure greeting, tools, guardrail, structured `{tone, text}` reply |
| `app/sarvam.py` | Sarvam STT/TTS clients, voice profiles, tone → persona + prosody mapping, v3 fallback |
| `app/kb.py` | Card catalog, live/snapshot card pages, FAQ search (BM25) |
| `app/hdfc_scraper.py` | Fetches and cleans hdfc.bank.in card pages |
| `app/storage.py` | Picks Redis (`REDIS_URL`) or SQLite for conversation memory and leads |
| `app/leads.py` | Lead storage (Redis or SQLite), application and callback emails (`.ics` invite) over SMTP |
| `app/main.py` | FastAPI routes, per-turn orchestration and timing |
| `static/` | Voice UI: AudioWorklet capture, WAV encoding, endpointing, barge-in, visualizer, voice picker |
| `data/catalog.json` | Curated summary of 20 consumer cards (fees, waivers, benefits, eligibility) |
| `data/cards/*.txt` | Snapshots of each card page |
| `data/faq.json` | Sample FAQ knowledge base |
| `scripts/build_kb.py` | Re-scrape card pages |

## 11. Known limitations

- Turn-based, not streaming: the agent's full reply is generated, then synthesised (see §5 for the path to streaming).
- Barge-in uses band-limited energy, spectral flatness and echo estimation, not a neural VAD or server-side AEC.
  Steady noise is rejected well. Babble (a TV, other people talking) is speech-like and can still interrupt; use the
  `low` preset or headphones there. A neural VAD such as Silero in the browser is the next step.
- On Vercel without `REDIS_URL`, conversation memory lives in each instance's `/tmp`. A turn routed to a different
  or recycled instance loses the conversation so far. Set `REDIS_URL` for any shared deployment.
- v4-flash personas exist only for some languages. Tamil, Telugu, Bengali and others use `bulbul:v3` with the same
  speaker name and prosody-only tone.
- Some generic FAQ figures (late-fee slabs, cash-withdrawal fee, point validity) are illustrative sample data.
- Demo, not an official HDFC Bank service. Card data comes from public pages on hdfc.bank.in (scraped December 2026).
