"""Knowledge base: card catalog, live/snapshot card pages, and FAQ search."""
from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from . import hdfc_scraper

log = logging.getLogger(__name__)

DATA = Path(__file__).resolve().parent.parent / "data"
LIVE_CACHE_TTL = 6 * 3600
_live_cache: dict[str, tuple[float, str]] = {}


@lru_cache
def catalog() -> list[dict]:
    return json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))


@lru_cache
def faq() -> list[dict]:
    return json.loads((DATA / "faq.json").read_text(encoding="utf-8"))


def catalog_brief() -> str:
    """Compact catalog used inside the system prompt."""
    rows = []
    for c in catalog():
        rows.append(
            f"- {c['name']} [{c['category']}] | Fee: {c['joining_fee']}; renewal {c['renewal_fee']}; "
            f"{c['fee_waiver']} | Best for: {c['best_for']} | Hook: {c.get('hook') or 'n/a'} | Benefits: {'; '.join(c['key_benefits'])} "
            f"| Eligibility: {c['eligibility']}"
        )
    return "\n".join(rows)


_ALIASES = {
    "regalia": "regalia-gold", "moneyback": "moneyback-plus", "money back": "moneyback-plus",
    "infinia": "infinia", "diners black": "diners-black", "dcb": "diners-black",
    "privilege": "diners-privilege", "neu infinity": "tata-neu-infinity", "neu plus": "tata-neu-plus",
    "tata neu": "tata-neu-infinity", "ornge": "swiggy-ornge", "orange": "swiggy-ornge",
    "blck": "swiggy-blck", "black swiggy": "swiggy-blck", "swiggy black": "swiggy-blck",
    "marriott": "marriott-bonvoy", "bonvoy": "marriott-bonvoy", "indian oil": "indianoil",
    "indianoil": "indianoil", "irctc": "irctc", "railway": "irctc", "uno": "phonepe-uno",
    "ultimo": "phonepe-ultimo", "pixel play": "pixel-play", "pixel go": "pixel-go",
    "upi rupay": "upi-rupay", "rupay": "upi-rupay", "millennia": "millennia", "millenia": "millennia",
    "freedom": "freedom",
}


def resolve_card(name: str) -> dict | None:
    q = name.lower().strip()
    for alias, slug in sorted(_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in q:
            return next(c for c in catalog() if c["slug"] == slug)
    names = {c["name"].lower(): c for c in catalog()}
    match = difflib.get_close_matches(q, list(names), n=1, cutoff=0.3)
    return names[match[0]] if match else None


KB_LIVE = os.getenv("KB_LIVE_FETCH", "0") == "1"


def card_page_text(slug: str) -> tuple[str, str]:
    """Return (text, source) for a card.

    Uses the bundled snapshot (data/cards, refreshed by scripts/build_kb.py) so a lookup takes milliseconds instead
    of a 1-3 s fetch from hdfc.bank.in in the middle of a call. Set KB_LIVE_FETCH=1 to prefer live pages.
    """
    snap = DATA / "cards" / f"{slug}.txt"
    if not KB_LIVE and snap.exists():
        return snap.read_text(encoding="utf-8"), "snapshot (hdfc.bank.in)"
    now = time.time()
    cached = _live_cache.get(slug)
    if cached and now - cached[0] < LIVE_CACHE_TTL:
        return cached[1], "live (cached)"
    try:
        text = hdfc_scraper.fetch_card_text(slug)
        _live_cache[slug] = (now, text)
        return text, "live hdfc.bank.in"
    except Exception as exc:
        log.warning("live fetch failed for %s: %s; using snapshot", slug, exc)
        snap = DATA / "cards" / f"{slug}.txt"
        return (snap.read_text(encoding="utf-8") if snap.exists() else ""), "snapshot"


_POINTS_TOPIC = re.compile(r"redeem|redemption|point|coin|cash ?back|worth|value|convert|conversion", re.I)
_RATE_TABLE = re.compile(r"\bequivalent( to)?:?$", re.I)                       # "1 Reward Point Equivalent to"
_RATE_LINE = re.compile(r"(\b1 [a-z ]*(point|rp|fp|xrp|neucoin)s?\b.*(=|equivalent)|=)\s*(up ?to\s*)?(to\s*)?"
                        r"(₹|rs|re|inr)?[.\s]*₹?\s*\d", re.I)


def _redemption_rates(lines: list[str]) -> list[int]:
    """Line numbers of what a point is worth. A rate table is taken whole: its rows ("CashBack ... = ₹1") often don't
    contain the words asked about, and a table with rows missing makes the wrong rate look right."""
    keep: set[int] = set()
    for i, ln in enumerate(lines):
        if _RATE_TABLE.search(ln):
            keep.update(range(max(0, i - 1), min(len(lines), i + 13)))
        elif _RATE_LINE.search(ln):
            keep.add(i)
    return sorted(keep)


def focus_text(text: str, topic: str | None, max_chars: int = 6000) -> str:
    """Return the parts of a card page most relevant to `topic` (or the start of the page)."""
    if not topic:
        return text[:max_chars]
    words = [w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) > 2]
    syn = {
        "fee": ["fee", "charges", "waiver", "annual", "joining", "renewal"],
        "fees": ["fee", "charges", "waiver", "annual", "joining", "renewal"],
        "eligibility": ["salaried", "self", "age", "income", "itr", "nationality"],
        "lounge": ["lounge", "priority"], "reward": ["reward", "points", "cashback", "redeem"],
        "rewards": ["reward", "points", "cashback", "redeem"], "documents": ["proof", "aadhaar", "pan", "passport"],
    }
    keys = set(words)
    for w in words:
        keys.update(syn.get(w, []))
    lines = text.splitlines()
    keep: set[int] = set()
    for i, ln in enumerate(lines):
        low = ln.lower()
        if any(k in low for k in keys):
            keep.update(range(max(0, i - 1), min(len(lines), i + 3)))
    rates = _redemption_rates(lines) if _POINTS_TOPIC.search(topic) else []
    picked = "\n".join(lines[i] for i in sorted(keep - set(rates))) or ("" if rates else text)
    if rates:   # first, so the length limit never cuts them
        picked = ("Redemption rates (the rate depends on how points are redeemed; if an option has no rate here, say "
                  "you'll confirm it, don't guess):\n" + "\n".join(lines[i] for i in rates)
                  + "\n\nOther details:\n" + picked)
    return picked[:max_chars]


# ---------------- FAQ search (tiny BM25 over curated FAQ + card-page FAQs) ----------------
_TOKEN = re.compile(r"[a-z0-9₹]+")
_STOP = set("the a an is are do does i my me to of for in on and or can what how which with you your it be will get".split())


def _tok(s: str) -> list[str]:
    return [t for t in _TOKEN.findall(s.lower()) if t not in _STOP]


@lru_cache
def _faq_corpus() -> list[tuple[str, str, str]]:
    docs = [(f["q"], f["a"], "HDFC sales FAQ") for f in faq()]
    # Also index the "Frequently Asked Questions" section of every card snapshot.
    for c in catalog():
        snap = DATA / "cards" / f"{c['slug']}.txt"
        if not snap.exists():
            continue
        txt = snap.read_text(encoding="utf-8")
        idx = txt.find("Frequently Asked Questions")
        if idx < 0:
            continue
        lines = txt[idx:].splitlines()[1:]
        q, buf = None, []
        for ln in lines:
            if ln.endswith("?"):
                if q and buf:
                    docs.append((q, " ".join(buf)[:900], c["name"]))
                q, buf = ln, []
            elif q and not ln.lower().startswith(("for more frequently", "view more")):
                buf.append(ln)
        if q and buf:
            docs.append((q, " ".join(buf)[:900], c["name"]))
    return docs


def search_faq(question: str, k: int = 4) -> list[dict]:
    docs = _faq_corpus()
    toks = [_tok(q + " " + q + " " + a + " " + src) for q, a, src in docs]  # question weighted 2x
    N = len(docs)
    avg = sum(map(len, toks)) / max(N, 1)
    df: dict[str, int] = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    qt = _tok(question)
    scored = []
    for i, t in enumerate(toks):
        score = 0.0
        for w in qt:
            f = t.count(w)
            if not f:
                continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            score += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(t) / avg))
        if score > 0:
            scored.append((score, i))
    scored.sort(reverse=True)
    return [{"question": docs[i][0], "answer": docs[i][1], "source": docs[i][2]} for _, i in scored[:k]]
