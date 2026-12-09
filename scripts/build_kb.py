"""Snapshot every HDFC credit card page into data/cards/<slug>.txt and build data/catalog.json.

Run:  .venv/bin/python scripts/build_kb.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.hdfc_scraper import CARDS, fetch_card_text, summarise  # noqa: E402

CARDS_DIR = ROOT / "data" / "cards"
CARDS_DIR.mkdir(parents=True, exist_ok=True)

catalog = []
for slug in CARDS:
    try:
        text = fetch_card_text(slug)
        (CARDS_DIR / f"{slug}.txt").write_text(text, encoding="utf-8")
        entry = summarise(slug, text)
        catalog.append(entry)
        print(f"ok   {slug:20s} {len(text):6d} chars  fees={len(entry['fees'])} elig={list(entry['eligibility'])}")
    except Exception as exc:  # keep going; a stale snapshot is better than none
        print(f"FAIL {slug}: {exc}")
    time.sleep(0.5)

(ROOT / "data" / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {len(catalog)} cards")
