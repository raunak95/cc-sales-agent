"""Voice helpers shared by the HTTP turn pipeline (main.py) and the LiveKit worker (voice_worker.py)."""
from __future__ import annotations

import re

from . import sarvam


def persona(voice: str | None) -> tuple[str, str, str]:
    """(voice_id, agent_name, gender) for a requested voice."""
    v = sarvam.resolve_voice(voice)
    return v, v.capitalize(), sarvam.VOICES[v]["gender"]


def tts_language(text: str, declared: str | None, hint: str) -> str:
    """Trust the script actually written; use the agent's declared language to split Hindi vs Marathi (both Devanagari)."""
    lang = sarvam.detect_tts_language(text, declared or hint)
    if declared in ("hi-IN", "mr-IN") and lang in ("hi-IN", "mr-IN"):
        return declared
    return lang


# Only cut where whitespace follows: a "." at the end of the streamed text so far may be a decimal ("2." of "2.5").
# Whatever is left when the reply ends is flushed as the last chunk.
_SENTENCE_END = re.compile(r"[.!?।॥](?=\s)")
_CLAUSE_END = re.compile(r"[.!?।॥,;:—](?=\s)")


def next_chunk(buf: str, first: bool) -> int:
    """Index to cut a speakable chunk from the streamed text, or 0 to wait for more.

    TTS time grows with text length (Sarvam: ~0.3 s for 4 words, ~0.6 s for 10, ~1.2 s for 25), so the first chunk
    is cut at the first clause boundary (a comma is enough) to get audio out fast. While it plays, the rest is
    synthesised one sentence at a time, each ready before the previous one ends.
    """
    if first:
        for m in _CLAUSE_END.finditer(buf):
            if m.end() >= 12:
                return m.end()
        if len(buf) > 70:                               # no boundary yet: cut at a word break
            k = buf.rfind(" ", 30, 70)
            return k + 1 if k > 0 else 0
        return 0
    for m in _SENTENCE_END.finditer(buf):
        if m.end() >= 40:
            return m.end()
    if len(buf) > 160:                                  # very long sentence: cut at a clause boundary
        k = max(buf.rfind(", ", 0, 160), buf.rfind("; ", 0, 160))
        return k + 1 if k > 60 else 0
    return 0


# Spoken while a tool call runs, so the caller isn't left in silence. Cached per voice and language.
FILLERS = {
    "en-IN": {"female": "One moment, let me check that.", "male": "One moment, let me check that."},
    "hi-IN": {"female": "एक सेकंड, मैं चेक करती हूँ।", "male": "एक सेकंड, मैं चेक करता हूँ।"},
}
