"""Fetches and cleans HDFC Bank credit card pages from https://www.hdfc.bank.in.

Used two ways:
  * offline, by scripts/build_kb.py to snapshot every card into data/cards/*.txt
  * live, by the agent's `read_hdfc_card_details` tool (with the snapshot as fallback)
"""
from __future__ import annotations

import re

import httpx
from bs4 import BeautifulSoup

BASE_URL = "https://www.hdfc.bank.in"
LISTING_URL = (
    "https://www.hdfc.bank.in/credit-cards?icid=website_organic_swiper_"
    "elevateyourlifestylewithpremiumcreditcards:banner-1:viewcreditcards"
)
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

# slug -> (display name, path, category)
CARDS: dict[str, tuple[str, str, str]] = {
    "millennia": ("Millennia Credit Card", "/credit-cards/millennia-credit-card", "Cashback"),
    "moneyback-plus": ("MoneyBack+ Credit Card", "/credit-cards/moneyback-plus-credit-card", "Everyday rewards"),
    "freedom": ("Freedom Credit Card", "/credit-cards/freedom-credit-card", "Entry level / first card"),
    "phonepe-uno": ("PhonePe HDFC Bank Uno Credit Card", "/credit-cards/phonepe-hdfc-bank-uno-credit-card", "Digital / UPI"),
    "phonepe-ultimo": ("PhonePe HDFC Bank Ultimo Credit Card", "/credit-cards/phonepe-hdfc-bank-ultimo-credit-card", "Digital / UPI"),
    "infinia": ("INFINIA Metal Edition Credit Card", "/credit-cards/infinia-credit-card", "Super premium (invite only)"),
    "diners-black": ("Diners Club Black Metal Edition Credit Card", "/credit-cards/diners-club-black-metal-edition-credit-card", "Super premium"),
    "pixel-play": ("PIXEL Play Credit Card", "/credit-cards/pixel-play-credit-card", "Digital"),
    "pixel-go": ("PIXEL Go Credit Card", "/credit-cards/pixel-go-credit-card", "Digital / entry level"),
    "upi-rupay": ("HDFC Bank UPI RuPay Credit Card", "/credit-cards/hdfc-bank-upi-rupay-credit-card", "Digital / UPI"),
    "regalia-gold": ("Regalia Gold Credit Card", "/credit-cards/regalia-gold-credit-card", "Premium travel & lifestyle"),
    "diners-privilege": ("Diners Club Privilege Credit Card", "/credit-cards/diners-privilege-credit-card", "Premium travel & lifestyle"),
    "tata-neu-infinity": ("Tata Neu Infinity HDFC Bank Credit Card", "/credit-cards/tata-neu-infinity-hdfc-bank-credit-card", "Co-branded (Tata Neu)"),
    "tata-neu-plus": ("Tata Neu Plus HDFC Bank Credit Card", "/credit-cards/tata-neu-plus-hdfc-bank-credit-card", "Co-branded (Tata Neu)"),
    "swiggy": ("Swiggy HDFC Bank Credit Card", "/credit-cards/swiggy-hdfc-bank-credit-card", "Co-branded (Swiggy) / food"),
    "swiggy-ornge": ("Swiggy Ornge HDFC Bank Credit Card", "/credit-cards/swiggy-ornge-hdfc-bank-credit-card", "Co-branded (Swiggy) / food"),
    "swiggy-blck": ("Swiggy BLCK HDFC Bank Credit Card", "/credit-cards/swiggy-blck-hdfc-bank-credit-card", "Co-branded (Swiggy) / premium"),
    "marriott-bonvoy": ("Marriott Bonvoy HDFC Bank Credit Card", "/credit-cards/marriott-bonvoy-credit-card", "Co-branded travel (hotels)"),
    "indianoil": ("IndianOil HDFC Bank Credit Card", "/credit-cards/indianoil-hdfc-bank-credit-card", "Fuel"),
    "irctc": ("IRCTC HDFC Bank Credit Card", "/credit-cards/irctc-credit-card", "Travel (rail)"),
}

# Lines that are UI chrome rather than product information.
_NOISE = {
    "skip to main content", "apply now", "click here", "click here.", "view more", "know more",
    "₹", "calculate savings", "reset", "(opens in a new tab)", "t&cs", "play video", "null",
    "next slide button is disabled.", "previous slide button is disabled.", "login now",
}
_CALC_RE = re.compile(r"^₹\s?[\d,]+$")


def fetch_html(url: str, timeout: float = 20.0) -> str:
    resp = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    return resp.text


def clean_card_page(html: str) -> str:
    """Return the product-relevant text of a card page, one fact per line."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav", "form"]):
        tag.decompose()
    root = soup.find("main") or soup.body or soup
    lines = [ln.strip() for ln in root.get_text("\n", strip=True).splitlines()]

    out: list[str] = []
    for ln in lines:
        low = ln.lower()
        if not ln or low in _NOISE or _CALC_RE.match(ln):
            continue
        out.append(ln)
    text = "\n".join(out)

    # Drop the interactive savings calculator block (sliders and estimates).
    text = re.sub(
        r"(Savings Calculator|Tell us how much you spend on).*?(More benefits th[ae]n ever before)",
        r"\2", text, flags=re.S,
    )
    # Drop the generic footer link farm but keep the card FAQs that follow it.
    text = re.sub(r"\nTypes of Credit Card\n.*?(\nFrequently Asked Questions\n)", r"\1", text, flags=re.S)
    # Glue together sentences split across inline links.
    text = re.sub(r"\n(?=[a-z(,.;:])", " ", text)
    return text.strip()


def fetch_card_text(slug: str) -> str:
    name, path, _ = CARDS[slug]
    return clean_card_page(fetch_html(BASE_URL + path))


_FEE_RE = re.compile(r"(Joining[^\n]*Fee[^\n]*|Renewal[^\n]*Fee[^\n]*|Annual[^\n]*Fee[^\n]*|Membership Fee[^\n]*)", re.I)
_WAIVER_RE = re.compile(r"([^\n]*(?:fee waive|waived|waiver of)[^\n]*)", re.I)


def summarise(slug: str, text: str) -> dict:
    """Extract a compact catalog entry from a cleaned card page."""
    name, path, category = CARDS[slug]
    lines = text.splitlines()
    # Headline benefits sit between the title and the first "What's in store" marker.
    try:
        start = next(i for i, l in enumerate(lines) if l.strip().lower() == name.lower() or name.split(" Credit")[0].lower() in l.lower())
    except StopIteration:
        start = 0
    headline: list[str] = []
    for l in lines[start + 1:start + 12]:
        if l.lower().startswith(("what's in store", "card benefits", "key features")):
            break
        if len(l) > 8 and l.lower() != name.lower():
            headline.append(l)

    fees = list(dict.fromkeys(m.strip() for m in _FEE_RE.findall(text) if len(m) < 220))[:4]
    waiver = list(dict.fromkeys(m.strip() for m in _WAIVER_RE.findall(text) if len(m) < 240 and "fuel" not in m.lower()))[:2]

    elig = {}
    for seg in ("Salaried", "Self Employed", "Self-Employed"):
        m = re.search(seg + r"\n(.*?)(?=\nSelf[ -]Employed|\nSave up to|\nApply Now|\nDocuments|\n[A-Z][a-z]+ [A-Z][a-z]+ in \d|$)", text, re.S)
        if m:
            block = [b for b in m.group(1).splitlines() if re.match(r"(Nationality|Age|Income|Gross|ITR|Net)", b)]
            if block:
                elig[seg.replace("-", " ")] = "; ".join(block[:4])
    return {
        "slug": slug,
        "name": name,
        "category": category,
        "url": BASE_URL + path,
        "headline_benefits": headline[:5],
        "fees": fees,
        "fee_waiver": waiver,
        "eligibility": elig,
    }
