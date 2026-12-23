"""End-to-end LiveKit call test: a scripted caller joins a room, speaks lines (synthesised with OpenAI TTS), and
prints what the agent said, when it started speaking, and the delay from the end of each line to the first reply audio.

Needs the web app, livekit-server and the voice worker running (see README, "Run locally").

    python scripts/livekit_call_test.py "English please." "Mostly Swiggy and Zomato, about eight thousand a month."

A line starting with "!" is spoken 1.5 s into the agent's previous reply, to test interrupting it.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time

import httpx
import numpy as np
from dotenv import load_dotenv
from livekit import rtc
from openai import AsyncOpenAI

load_dotenv(".env")
BASE = os.getenv("APP_URL", "http://127.0.0.1:8000")
SR = 24000
FRAME = SR // 100                     # 10 ms


async def speech(client: AsyncOpenAI, text: str) -> np.ndarray:
    try:
        r = await client.audio.speech.create(model="gpt-4o-mini-tts", voice="cedar", input=text, response_format="pcm",
                                             instructions="Indian English accent, natural pace.")
        return np.frombuffer(r.content, dtype=np.int16)
    except Exception:   # OpenAI unavailable: Sarvam's voice instead (MP3 decoded with ffmpeg)
        import subprocess
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from app import models
        lang = "hi-IN" if any("\u0900" <= ch <= "\u097f" for ch in text) else "en-IN"
        mp3 = await models.text_to_speech("sarvam/bulbul:v3", text, lang, "shubh")
        pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "-", "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                             input=mp3, capture_output=True, check=True).stdout
        return np.frombuffer(pcm, dtype=np.int16)


async def main(lines: list[str]) -> None:
    oai = AsyncOpenAI()
    clips = await asyncio.gather(*(speech(oai, t.lstrip("!")) for t in lines))
    async with httpx.AsyncClient(timeout=30) as http:
        call = (await http.post(f"{BASE}/api/livekit/session", json={})).json()
    sid = call["session_id"]
    print("session", sid)

    room = rtc.Room()
    t_start = time.perf_counter()
    stamp = lambda: f"{time.perf_counter() - t_start:6.2f}s"   # noqa: E731
    agent_audio_on = asyncio.Event()
    state = {"agent": "", "last_loud": 0.0, "loud_since": None}
    done_tasks: list[asyncio.Task] = []

    def on_text(reader: rtc.TextStreamReader, identity: str) -> None:
        async def read():
            text = await reader.read_all()
            final = reader.info.attributes.get("lk.transcription_final") == "true"
            who = "AGENT" if not identity.startswith("caller") else "YOU  "
            if final and text.strip():
                print(f"{stamp()} {who}: {text.strip()}")
        done_tasks.append(asyncio.create_task(read()))
    room.register_text_stream_handler("lk.transcription", on_text)

    @room.on("participant_attributes_changed")
    def on_attrs(changed, participant) -> None:
        if "lk.agent.state" in changed:
            state["agent"] = changed["lk.agent.state"]
        if "call.reply_ms" in changed:
            print(f"   [agent measured: replied {int(changed['call.reply_ms'].split(':')[0]) / 1000:.2f} s after the caller stopped]")

    @room.on("track_subscribed")
    def on_track(track, pub, participant) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return

        async def listen():
            async for ev in rtc.AudioStream(track, sample_rate=SR, num_channels=1):
                a = np.frombuffer(ev.frame.data, dtype=np.int16)
                if a.size and np.sqrt(np.mean(a.astype(np.float32) ** 2)) > 300:
                    state["last_loud"] = time.perf_counter()
                    agent_audio_on.set()
        done_tasks.append(asyncio.create_task(listen()))

    await room.connect(call["url"], call["token"])
    source = rtc.AudioSource(SR, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", source)
    await room.local_participant.publish_track(track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))

    pending = np.zeros(0, dtype=np.int16)

    async def feeder():          # a live mic: real-time frames, silence when not speaking
        nonlocal pending
        while True:
            if pending.size >= FRAME:
                chunk, pending = pending[:FRAME], pending[FRAME:]
            else:
                chunk = np.zeros(FRAME, dtype=np.int16)
            await source.capture_frame(rtc.AudioFrame(chunk.tobytes(), SR, 1, FRAME))
    feed = asyncio.create_task(feeder())

    async def quiet_for(seconds: float, timeout: float = 60) -> None:
        """Wait until the agent has spoken and then gone quiet for `seconds`."""
        end = time.perf_counter() + timeout
        await asyncio.wait_for(agent_audio_on.wait(), timeout)
        while time.perf_counter() < end:
            if time.perf_counter() - state["last_loud"] > seconds and state["agent"] in ("listening", ""):
                return
            await asyncio.sleep(0.05)

    await quiet_for(1.5)                          # greeting
    for i, (text, clip) in enumerate(zip(lines, clips)):
        if text.startswith("!"):                  # barge in: talk over the agent's reply
            await asyncio.sleep(1.5)
            text = text[1:]
        agent_audio_on.clear()
        pending = np.concatenate([pending, clip])
        print(f"{stamp()} (speaking {len(clip) / SR:.1f} s) {text}")
        await asyncio.sleep(len(clip) / SR)
        t_end = time.perf_counter()
        await asyncio.wait_for(agent_audio_on.wait(), 60)
        print(f"{stamp()}   -> first reply audio {time.perf_counter() - t_end:.2f} s after the line ended")
        if i + 1 < len(lines) and lines[i + 1].startswith("!"):
            continue                              # the next line interrupts this reply
        await quiet_for(1.5)
    await asyncio.sleep(12 if lines[-1].startswith("!") else 1)   # hear the answer to a last-line interruption
    feed.cancel()
    await room.disconnect()
    async with httpx.AsyncClient(timeout=120) as http:
        await http.post(f"{BASE}/api/session/end", json={"session_id": sid})
    print("ended", sid)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["English please.", "Mostly Swiggy and Zomato, about eight thousand a month."]))
