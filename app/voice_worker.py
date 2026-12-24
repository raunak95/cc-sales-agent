"""LiveKit voice worker: one job per call, joined to the caller's room.

LiveKit owns the real-time voice layer: WebRTC audio (with the browser's echo cancellation), voice activity detection
(Silero), end-of-turn detection (LiveKit's multilingual turn-detector model), interruptions, and streaming audio and
transcripts back to the caller. This worker plugs our own pieces into it: Sarvam streaming STT (batch STT as the
fallback), the sales agent (OpenAI Agents SDK, `agent.respond_stream`), the model registry with the Sarvam -> OpenAI
fallback, clause-by-clause TTS, conversation memory and traces. The web app (main.py) issues the call tokens and
runs /observe and the post-call grader.

Run it next to the web app:  python -m livekit.agents start app/voice_worker.py --dev
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterable
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

from livekit import rtc  # noqa: E402
from livekit.agents import (  # noqa: E402
    DEFAULT_API_CONNECT_OPTIONS,
    Agent,
    AgentServer,
    AgentSession,
    APIConnectOptions,
    FlushSentinel,
    JobContext,
    JobProcess,
    LanguageCode,
    ModelSettings,
    llm,
    stt,
    tts,
)
from livekit.agents.utils import AudioBuffer  # noqa: E402
from livekit.plugins import silero  # noqa: E402

try:  # Sarvam's streaming STT over a WebSocket; without the plugin every utterance is transcribed after it ends
    from livekit.plugins import sarvam as sarvam_lk  # noqa: E402
except Exception:  # pragma: no cover
    sarvam_lk = None

from . import agent, models, storage, traces  # noqa: E402
from .voice import FILLERS, next_chunk, persona, tts_language  # noqa: E402

try:  # loads the local end-of-turn model; falls back to silence-only endpointing if its files are missing
    from livekit.plugins.turn_detector.multilingual import MultilingualModel  # noqa: E402
except Exception:  # pragma: no cover
    MultilingualModel = None

log = logging.getLogger("voice_worker")

AGENT_NAME = os.getenv("LIVEKIT_AGENT_NAME", "card-agent")
TTS_SAMPLE_RATE = 24000          # Sarvam and OpenAI both return 24 kHz MP3
STT_SAMPLE_RATE = 16000          # Sarvam STT works best at 16 kHz
# Stream the caller's audio to Sarvam while they talk (final transcript ~0.4 s after they stop, against ~0.55 s
# for transcribing each utterance after the VAD has cut it). STT_STREAMING=0 switches back to the batch STT.
STT_STREAMING = os.getenv("STT_STREAMING", "1").lower() not in ("0", "false", "no")

# "Pause before reply" setting. With the turn detector, min_delay applies when the words sound finished and
# max_delay when they trail off ("and…", "मतलब…"), so a pause to think isn't cut off.
PAUSES = {
    "short": {"min_delay": 0.4, "max_delay": 2.0},
    "normal": {"min_delay": 0.5, "max_delay": 3.0},
    "long": {"min_delay": 1.0, "max_delay": 4.5},
}


@dataclass
class CallState:
    """Per-call state shared by the STT, the agent and the TTS of one LiveKit job."""
    session_id: str
    voice: str
    name: str
    gender: str
    stt_model: str
    llm_model: str
    tts_model: str
    language: str = "en-IN"          # the call's language once chosen; sent to STT as a hint
    language_known: bool = False
    tone: str = "warm"               # tone and language of the reply being spoken
    reply_language: str = "en-IN"
    interrupted: bool = False        # the caller cut off the last reply
    heard_fraction: float | None = None
    last_reply: str = ""
    stt_spans: list = field(default_factory=list)   # set by the STT, consumed by the next turn
    batch_stt_used: bool = False     # the batch STT (fallback) produced the last transcript and logged its own span
    stt_stream: object = None        # the live Sarvam stream, flushed as soon as the caller goes quiet
    eou: dict = field(default_factory=dict)
    turn: dict | None = None         # the turn being answered; written to traces once it has been spoken


# ----------------------------------------------------------------------------- speech-to-text
class CardSTT(stt.STT):
    """Our STT registry (Sarvam saaras:v4 by default, OpenAI fallback) as a LiveKit STT.

    Batch: LiveKit's VAD cuts each utterance and this transcribes it. The fallback for Sarvam's streaming STT, and
    the STT for OpenAI models (which have no streaming option here).
    """

    def __init__(self, st: CallState) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._st = st

    @property
    def model(self) -> str:
        return self._st.stt_model

    @property
    def provider(self) -> str:
        return self._st.stt_model.split("/")[0]

    async def _recognize_impl(self, buffer: AudioBuffer, *, language=None,
                              conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> stt.SpeechEvent:
        st = self._st
        frame = rtc.combine_audio_frames(buffer)
        if frame.sample_rate != STT_SAMPLE_RATE or frame.num_channels != 1:
            rs = rtc.AudioResampler(frame.sample_rate, STT_SAMPLE_RATE, num_channels=frame.num_channels)
            frames = rs.push(frame) + rs.flush()
            frame = rtc.combine_audio_frames(frames) if frames else frame
        wav = frame.to_wav_bytes()
        t0 = time.perf_counter()
        hint = st.language if st.language_known else None
        text, lang = await models.speech_to_text(st.stt_model, wav, "turn.wav", "audio/wav", hint)
        dur = round((time.perf_counter() - t0) * 1000)
        st.batch_stt_used = True
        st.stt_spans.append({"kind": "stt", "name": st.stt_model, "dur_ms": dur,
                       "input": f"{len(wav) // 1024} KB audio ({frame.duration:.1f} s), language hint {hint or 'auto'}",
                       "output": f"{text} [{lang}]"})
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                               alternatives=[stt.SpeechData(language=LanguageCode(lang or "en-IN"), text=text or "")])


if sarvam_lk is not None:
    class _FlushableSarvamSTT(sarvam_lk.STT):
        """Keeps a handle on its live stream so the worker can flush it when the VAD hears the caller stop.
        Left alone, Sarvam waits for its own end-of-speech detection, or LiveKit flushes at the end of the turn:
        either way the final transcript came ~0.7 s after the caller stopped instead of ~0.4 s."""
        def __init__(self, st: CallState, **kw):
            super().__init__(**kw)
            self._st = st

        def stream(self, **kw):
            s = super().stream(**kw)
            self._st.stt_stream = s
            return s


def flush_stt(st: CallState) -> None:
    s = st.stt_stream
    if s is not None:
        try:
            s.flush()
        except Exception as exc:   # closed stream (reconnect or fallback): the turn still ends via LiveKit's flush
            log.debug("could not flush STT: %s", exc)


def make_stt(st: CallState, vad) -> stt.STT:
    """Sarvam streaming STT when the call uses a Sarvam model, with our batch STT (Sarvam REST, then OpenAI) as the
    fallback if the stream fails. OpenAI STT models are batch only."""
    model = st.stt_model.split("/", 1)
    if STT_STREAMING and sarvam_lk is not None and model[0] == "sarvam":
        try:
            # "unknown" = detect the language of every utterance (the caller may switch language mid-call).
            # flush_signal: LiveKit flushes the stream when the caller stops, so the final comes without
            # waiting for Sarvam's own end-of-speech detection (measured ~0.41 s against ~0.67 s).
            streaming = _FlushableSarvamSTT(st, model=model[1], language="unknown", flush_signal=True)
            return stt.FallbackAdapter([streaming, CardSTT(st)], vad=vad)
        except Exception as exc:
            log.warning("streaming STT unavailable, transcribing each utterance instead: %s", exc)
    return CardSTT(st)


# ----------------------------------------------------------------------------- text-to-speech
class _Clip(tts.ChunkedStream):
    def __init__(self, *, owner: CardTTS, text: str, language: str, tone: str, conn_options: APIConnectOptions):
        super().__init__(tts=owner, input_text=text, conn_options=conn_options)
        self._owner, self._language, self._tone = owner, language, tone

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        st = self._owner.st
        audio = await models.text_to_speech(st.tts_model, self.input_text, self._language, st.voice, self._tone)
        output_emitter.initialize(request_id=uuid.uuid4().hex, sample_rate=TTS_SAMPLE_RATE, num_channels=1,
                                  mime_type="audio/mpeg")
        output_emitter.push(audio)
        output_emitter.flush()


class CardTTS(tts.TTS):
    """Our TTS registry (Sarvam bulbul with tone personas by default, OpenAI fallback) as a LiveKit TTS."""

    def __init__(self, st: CallState) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=TTS_SAMPLE_RATE,
                         num_channels=1)
        self.st = st

    @property
    def model(self) -> str:
        return self.st.tts_model

    @property
    def provider(self) -> str:
        return self.st.tts_model.split("/")[0]

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
                   language: str | None = None, tone: str | None = None) -> _Clip:
        return _Clip(owner=self, text=text, language=language or self.st.reply_language, tone=tone or self.st.tone,
                     conn_options=conn_options)


class _AgentsSDK(llm.LLM):
    """Placeholder so LiveKit runs its LLM step; SalesAgent.llm_node replaces it with the OpenAI Agents SDK."""

    @property
    def model(self) -> str:
        return "openai-agents-sdk"

    def chat(self, **_):  # never called
        raise NotImplementedError("SalesAgent.llm_node runs the agent")


# ----------------------------------------------------------------------------- the agent
class SalesAgent(Agent):
    def __init__(self, st: CallState) -> None:
        super().__init__(instructions="(the sales agent's instructions live in app/agent.py)")
        self.st = st
        self._refusal: str | None = None

    async def on_enter(self) -> None:
        st = self.st
        text = await agent.seed_greeting(st.session_id, st.name)   # also stored as the first assistant message
        st.tone, st.reply_language, st.last_reply = "warm", "en-IN", text
        self.session.say(text, add_to_chat_ctx=True)
        asyncio.create_task(_warm_up(st))   # runs while the ~12 s greeting plays

    async def llm_node(self, chat_ctx: llm.ChatContext, tools: list, model_settings: ModelSettings):
        """One turn of the existing sales agent: streamed text, tools, guardrail and memory in app/agent.py."""
        st = self.st
        # Everything the caller said since our last reply: a pause mid-sentence can split one turn into pieces.
        parts: list[str] = []
        for m in reversed(chat_ctx.items):
            if getattr(m, "type", "") != "message":
                continue
            if m.role == "assistant":
                break
            if m.role == "user" and m.text_content:
                parts.append(m.text_content.strip())
        user_text = " ".join(reversed(parts))
        if not user_text:
            return
        t0 = time.perf_counter()
        stt_spans, st.stt_spans = st.stt_spans, []
        interrupted, heard = st.interrupted, st.heard_fraction   # cleared only once this reply completes
        st.turn = {"t0": t0, "user_text": user_text, "stt_spans": stt_spans, "eou": dict(st.eou), "tts_spans": [],
                   "t_first_audio": None, "interrupted": interrupted, "heard_fraction": heard,
                   "language": st.language}
        st.eou = {}
        retracted, final = False, None
        try:
            async for ev in self._turn(user_text, interrupted, heard, t0):
                if ev["type"] == "final":
                    final = ev
                elif ev["type"] == "retract":
                    retracted = True   # the guardrail tripped after words were spoken: stop, then say the refusal
                elif ev["type"] == "text_end":
                    if not retracted:
                        yield FlushSentinel()   # voice the last piece now instead of when the LLM stream closes
                elif not retracted and (text := self._speak(ev)):
                    yield text
        except (asyncio.CancelledError, GeneratorExit):
            # LiveKit dropped this reply (the caller kept talking). The agent run is stopped; remove the caller's
            # words it already saved, since the next turn resends them together with what follows.
            asyncio.create_task(_forget_unanswered(st.session_id, user_text))
            raise
        if final is None:
            return
        st.interrupted, st.heard_fraction = False, None
        reply = final["reply"]
        st.last_reply = reply.text
        if reply.language:
            if reply.language != st.language or not st.language_known:
                asyncio.create_task(self._publish_language(reply.language))
            st.language, st.language_known = reply.language, True
        st.turn.update(final=final, reply=reply)
        if retracted:
            asyncio.create_task(self._refuse(reply.text))

    def _turn(self, user_text: str, interrupted: bool, heard: float | None, t0: float):
        st = self.st
        return agent.respond_stream(st.session_id, user_text, st.language, st.name, st.gender, interrupted, heard,
                                    model=st.llm_model, t_ref=t0)

    def _speak(self, ev: dict) -> str | None:
        """Text to voice for one agent event; tone and language are set before the words they apply to."""
        st = self.st
        if ev["type"] == "start":
            st.tone, st.reply_language = ev["tone"], ev["language"]
        elif ev["type"] == "filler":          # a tool call adds seconds: say "one moment" first
            phrase = FILLERS.get(st.language, {}).get(st.gender)
            if phrase:
                st.tone = "neutral"
                return phrase + " "
        elif ev["type"] == "delta":
            return ev["text"]
        return None

    async def _publish_reply_time(self, turn: dict) -> None:
        """Shown to the caller as "Replied in X s after you stopped talking" (participant attribute `call.reply_ms`)."""
        await asyncio.sleep(0)
        eou = turn.get("eou") or self.st.eou or {}
        pause = eou.get("end_of_utterance_delay")
        if pause is None or not turn.get("stt_spans"):   # typed turn, or the turn wasn't measured
            return
        ms = round((pause + turn["t_first_audio"] - turn["t0"]) * 1000)
        try:
            await self.session.room_io.room.local_participant.set_attributes(
                {"call.reply_ms": f"{ms}:{uuid.uuid4().hex[:6]}"})   # unique, so a repeat value still fires
        except Exception as exc:
            log.debug("could not publish reply time: %s", exc)

    async def _publish_language(self, lang: str) -> None:
        """Shown as the language chip in the UI (participant attribute `call.language`)."""
        try:
            await self.session.room_io.room.local_participant.set_attributes({"call.language": lang})
        except Exception as exc:
            log.debug("could not publish language: %s", exc)

    async def _refuse(self, text: str) -> None:
        await self.session.interrupt()
        self.st.tone = "serious"
        self.session.say(text, add_to_chat_ctx=True)

    async def tts_node(self, text: AsyncIterable[str], model_settings: ModelSettings):
        """Clause-by-clause TTS: the first clip is cut at the first comma, later sentences are voiced in parallel
        while earlier ones play, and frames are emitted in order."""
        st = self.st
        tts_obj: CardTTS = self.session.tts   # type: ignore[assignment]
        queue: asyncio.Queue[asyncio.Task | None] = asyncio.Queue()
        turn = st.turn

        async def clip(chunk: str, lang: str, tone: str) -> list[rtc.AudioFrame]:
            s = time.perf_counter()
            err = None
            try:
                return [ev.frame async for ev in tts_obj.synthesize(chunk, language=lang, tone=tone)]
            except Exception as exc:
                err = str(exc)[:300]
                log.error("TTS error: %s", exc)
                return []
            finally:
                if turn is not None and turn is st.turn:
                    turn["tts_spans"].append({"kind": "tts", "name": st.tts_model, "input": chunk, "language": lang,
                                              "tone": tone, "start_ms": round((s - turn["t0"]) * 1000),
                                              "dur_ms": round((time.perf_counter() - s) * 1000), "error": err})

        def spawn(chunk: str) -> None:
            chunk = chunk.strip()
            if chunk:
                lang = tts_language(chunk, st.reply_language, st.language)
                queue.put_nowait(asyncio.create_task(clip(chunk, lang, st.tone)))

        async def produce() -> None:
            buf, first = "", True
            async for piece in text:
                buf += piece
                while (k := next_chunk(buf, first)):
                    spawn(buf[:k])
                    buf, first = buf[k:], False
            spawn(buf)
            queue.put_nowait(None)

        producer = asyncio.create_task(produce())
        pending: list[asyncio.Task] = []
        try:
            while (task := await queue.get()) is not None:
                pending.append(task)
                for frame in await task:
                    if turn is not None and turn["t_first_audio"] is None:
                        turn["t_first_audio"] = time.perf_counter()
                        asyncio.create_task(self._publish_reply_time(turn))
                    yield frame
        finally:
            producer.cancel()
            while not queue.empty():
                t = queue.get_nowait()
                if t is not None:
                    pending.append(t)
            for t in pending:
                t.cancel()


async def _forget_unanswered(session_id: str, user_text: str) -> None:
    """Remove the caller's message from the agent's memory if a dropped reply saved it without an answer."""
    await asyncio.sleep(0.3)      # let the cancelled run stop
    try:
        async with storage.conversation(session_id) as mem:
            items = await mem.get_items(limit=1)
            last = items[-1] if items else None
            content = last.get("content") if isinstance(last, dict) else None
            if isinstance(content, list):
                content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
            if last and last.get("role") == "user" and isinstance(content, str) and content.endswith(user_text):
                await mem.pop_item()
    except Exception as exc:
        log.warning("could not tidy memory after a dropped reply: %s", exc)


async def _warm_up(st: CallState) -> None:
    """One throwaway agent turn in this fresh job process, so the caller's first turn doesn't pay for new
    connections to OpenAI and an uncached prompt (measured: ~3.9 s cold against ~1.3 s warm to the first words)."""
    sid = f"warmup-{st.session_id}"
    try:
        async for _ in agent.respond_stream(sid, "Hello.", "en-IN", st.name, st.gender, model=st.llm_model):
            pass
    except Exception as exc:
        log.warning("warm-up failed: %s", exc)
    finally:
        try:
            async with storage.conversation(sid) as mem:
                await mem.clear_session()
        except Exception:
            pass


# ----------------------------------------------------------------------------- tracing (off the hot path)
async def _write_turn(st: CallState, turn: dict, interrupted_after: bool) -> None:
    final, reply = turn.get("final"), turn.get("reply")
    if not final or not reply:
        return
    t0 = turn["t0"]
    eou = turn.get("eou") or {}
    tr = final.get("trace") or {}
    stt_spans = turn.get("stt_spans") or []
    voice = bool(stt_spans)
    # The turn's clock starts when the caller stops talking (time 0). The agent starts `pause` later, once the
    # turn detector has decided they're done; the transcript was ready `transcribed` after they stopped.
    pause = round(eou.get("end_of_utterance_delay", 0) * 1000) if voice else 0
    transcribed = round(eou.get("transcription_delay", 0) * 1000) if voice else 0
    for sp in stt_spans:
        if sp.get("streaming"):    # audio streamed while they talked; the final came `transcribed` after they stopped
            sp["start_ms"], sp["dur_ms"] = 0, transcribed
        else:                      # whole utterance sent after the VAD cut it; it ends when the transcript arrived
            sp["start_ms"] = transcribed - sp.get("dur_ms", 0)
    stt_span = stt_spans[-1] if stt_spans else None
    shifted = [{**sp, "start_ms": (sp.get("start_ms") or 0) + pause} for sp in tr.get("spans", []) + turn["tts_spans"]]
    timings = {
        "pause_ms": pause or None,
        "stt_ms": (transcribed if stt_span.get("streaming") else stt_span.get("dur_ms")) if stt_span else None,
        "stt_streaming": True if stt_span and stt_span.get("streaming") else None,
        "stt_pieces": len(stt_spans) if len(stt_spans) > 1 else None,
        "agent_start_ms": pause or None,
        "agent_first_ms": final.get("first_ms"),
        # end of the caller's speech (or the typed message arriving) -> first audio of the reply
        "first_audio_ms": pause + round(((turn["t_first_audio"] or time.perf_counter()) - t0) * 1000),
        "total_ms": pause + round((time.perf_counter() - t0) * 1000),
    }
    spans = stt_spans + shifted
    await traces.add_turn(st.session_id, {
        "user_text": turn["user_text"], "language": turn["language"], "input_mode": "voice" if stt_span else "text",
        "reply": reply.text, "tone": reply.tone, "reply_language": reply.language,
        "interrupted": turn["interrupted"], "heard_fraction": turn["heard_fraction"], "blocked": final["blocked"],
        "held_for_guardrail": tr.get("held_for_guardrail"), "retracted": tr.get("retracted"),
        "agent_input": tr.get("input"), "trace_id": tr.get("trace_id"),
        "timings": {k: v for k, v in timings.items() if v is not None},
        "models": {"stt": st.stt_model if stt_span else "typed", "llm": st.llm_model, "tts": st.tts_model},
        "spans": sorted(spans, key=lambda s: s.get("start_ms", 0)),
        "cut_off_by_caller": interrupted_after, "transport": "livekit", "clock": "speech_end",
    })


# ----------------------------------------------------------------------------- server
def prewarm(proc: JobProcess) -> None:
    # 0.3 s of silence ends a stretch of speech (default 0.55 s), so transcription starts sooner. Whether the turn
    # is over is decided by the turn detector and the pause setting, not by this.
    proc.userdata["vad"] = silero.VAD.load(min_silence_duration=0.3)


server = AgentServer(setup_fnc=prewarm)


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    meta = json.loads(ctx.job.metadata or "{}")
    voice, name, gender = persona(meta.get("voice"))
    st = CallState(session_id=ctx.room.name, voice=voice, name=name, gender=gender,
                   stt_model=models.resolve_stt(meta.get("stt")), llm_model=models.resolve_llm(meta.get("llm")),
                   tts_model=models.resolve_tts(meta.get("tts")))
    turn_detection = "vad"
    if MultilingualModel is not None:
        try:
            turn_detection = MultilingualModel()
        except Exception as exc:
            log.warning("turn detector unavailable, using silence only: %s", exc)

    session = AgentSession(
        stt=make_stt(st, ctx.proc.userdata["vad"]), llm=_AgentsSDK(), tts=CardTTS(st), vad=ctx.proc.userdata["vad"],
        turn_handling={
            "turn_detection": turn_detection,
            "endpointing": PAUSES.get(meta.get("pause") or "normal", PAUSES["normal"]),
            "interruption": {"mode": "vad", "min_duration": 0.6},
            # Off: a speculative reply would run the agent (and write to its memory) before the turn is final.
            "preemptive_generation": {"enabled": False},
        },
        user_away_timeout=None,
        tts_text_transforms=[],   # replies are plain spoken text; the markdown filter would hold text back
    )

    @session.on("metrics_collected")
    def _metrics(ev) -> None:
        m = ev.metrics
        if getattr(m, "type", "") == "eou_metrics":
            st.eou = {"end_of_utterance_delay": m.end_of_utterance_delay,
                      "transcription_delay": m.transcription_delay}
            log.info("end of turn: transcript %.0f ms and turn decided %.0f ms after the caller stopped",
                     m.transcription_delay * 1000, m.end_of_utterance_delay * 1000)

    @session.on("user_state_changed")
    def _user_state(ev) -> None:   # VAD: the caller went quiet -> get the final transcript now
        if ev.old_state == "speaking" and ev.new_state != "speaking":
            flush_stt(st)

    @session.on("user_input_transcribed")
    def _transcribed(ev) -> None:   # a span for each streamed transcript (the batch STT logs its own)
        if not ev.is_final or not (ev.transcript or "").strip():
            return
        if st.batch_stt_used:
            st.batch_stt_used = False
            return
        st.stt_spans.append({"kind": "stt", "name": f"{st.stt_model} (streaming)", "streaming": True,
                             "input": "caller's audio, streamed while they spoke; language auto-detected",
                             "output": f"{ev.transcript} [{ev.language or '?'}]"})

    @session.on("conversation_item_added")
    def _item(ev) -> None:
        item = ev.item
        if getattr(item, "role", "") != "assistant":
            return
        heard = item.text_content or ""
        if item.interrupted and heard.strip():   # tell the agent next turn how much of its reply the caller heard
            st.interrupted = True
            st.heard_fraction = round(min(1.0, len(heard) / max(1, len(st.last_reply))), 2)
        turn, st.turn = st.turn, None
        if turn is not None:
            asyncio.create_task(_write_turn(st, turn, bool(item.interrupted)))

    await session.start(agent=SalesAgent(st), room=ctx.room)

    @ctx.room.local_participant.register_rpc_method("interrupt")
    async def _interrupt(data: rtc.RpcInvocationData) -> str:   # the caller tapped the mic while the agent spoke
        session.interrupt()
        return "ok"

    async def _closed() -> None:
        await traces.update_call(st.session_id, ended_at=time.time())
    ctx.add_shutdown_callback(_closed)

