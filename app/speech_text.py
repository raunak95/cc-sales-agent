"""Rewrite reply text into what the voice should say.

TTS engines read digit strings glued to letters or hyphens as separate digits ("10X" -> "one zero X",
"10-digit" -> "one zero D I G I T"). For English we spell every number out in words (Indian numbering: lakh,
crore), except phone numbers and reference codes, which are read digit by digit. For other languages the engine's
own number reading is kept and only the glued forms are split apart. The displayed transcript is never changed.
"""
from __future__ import annotations

import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_DIGIT = dict(zip("0123456789", _ONES[:10]))
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
        "twelve": "twelfth"}


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return _TENS[t] + (f" {_ONES[o]}" if o else "")


def _below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    if not h:
        return _below_100(r)
    return f"{_ONES[h]} hundred" + (f" {_below_100(r)}" if r else "")


def number_words(n: int) -> str:
    """Indian numbering: 1,50,000 -> 'one lakh fifty thousand'."""
    if n < 1000:
        return _below_1000(n)
    parts = []
    for size, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand")):
        if n >= size:
            q, n = divmod(n, size)
            parts.append(f"{number_words(q)} {name}")
    if n:
        parts.append(_below_1000(n))
    return " ".join(parts)


def _ordinal(n: int) -> str:
    words = number_words(n).split()
    last = words[-1]
    if last in _ORD:
        words[-1] = _ORD[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _num(s: str) -> str:
    """'9,600' / '2.5' / '07' -> words."""
    s = s.replace(",", "")
    if "." in s:
        whole, frac = s.split(".", 1)
        return f"{number_words(int(whole or 0))} point " + " ".join(_DIGIT[d] for d in frac)
    return number_words(int(s))


def _digits(s: str) -> str:
    """Read a phone number digit by digit, pausing (comma) between the groups it was written in."""
    groups = [g for g in re.split(r"[\s\-.]+", s.strip().lstrip("+")) if g]
    if len(groups) == 1 and len(groups[0]) == 10:            # 9876543210 -> 98765 43210
        groups = [groups[0][:5], groups[0][5:]]
    if all(len(g) == 1 for g in groups):                     # "9 8 7 6 5 4 3 2 1 0" -> read as 5 + 5
        flat = "".join(groups)
        groups = [flat[i:i + 5] for i in range(0, len(flat), 5)]
    return ", ".join(" ".join(_DIGIT[d] for d in g) for g in groups)


def _spell_code(m: re.Match) -> str:
    """APP-7F3K2Q9A -> 'A P P, seven F three K two Q nine A'."""
    head, tail = m.group(1), m.group(2)
    return " ".join(head) + ", " + " ".join(_DIGIT.get(c, c) for c in tail)


_CODE = re.compile(r"\b([A-Z]{2,4})-(?=[A-Z]*\d)([A-Z0-9]{4,12})\b")
_PHONE = re.compile(r"(?<![\w,.])\+?\d(?:[ \-]?\d){9,13}(?!\w|,\d)")
_DATE = re.compile(r"\b(20\d\d)-(\d{2})-(\d{2})\b")
_MONTHS = ("January February March April May June July August September October November December").split()
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_RANGE = re.compile(r"(?<=\d)\s?[–—-]\s?(?=\d)")
_RUPEE = re.compile(r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*(?:\.\d+)?)(\s*(?:lakh|crore|thousand|k)\b)?", re.I)
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?(%|st|nd|rd|th|[xX]|k|K)?(?=\b|[\s.,;:!?)%-]|$)")


def _time(m: re.Match) -> str:
    h, mm = int(m.group(1)), int(m.group(2))
    if mm == 0:
        return number_words(h)
    return f"{number_words(h)} {'oh ' + _ONES[mm] if mm < 10 else _below_100(mm)}"


def _number(m: re.Match) -> str:
    whole, frac, suffix = m.group(1), m.group(2) or "", m.group(3) or ""
    if len(whole) > 1 and whole.startswith("0") and "," not in whole:   # "07" etc.: read digits
        return " ".join(_DIGIT[d] for d in whole)
    words = _num(whole + frac)
    s = suffix.lower()
    if s == "%":
        return f"{words} percent"
    if s in ("st", "nd", "rd", "th") and not frac:
        return _ordinal(int(whole.replace(",", "")))
    if s == "x":
        return f"{words} X"
    if s == "k":
        return f"{words} thousand"
    return words


def _english(text: str) -> str:
    text = _CODE.sub(_spell_code, text)
    text = _PHONE.sub(lambda m: _digits(m.group(0)), text)
    text = _DATE.sub(lambda m: f"{_ordinal(int(m.group(3)))} {_MONTHS[int(m.group(2)) - 1]}"
                     if 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31 else m.group(0), text)
    text = _RUPEE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''} rupees", text)
    text = _TIME.sub(_time, text)
    text = _RANGE.sub(" to ", text)
    text = _NUMBER.sub(_number, text)
    text = re.sub(r"(?<=[a-z]) ?- ?(?=[a-zA-Z])", " ", text)       # "ten-digit" -> "ten digit"
    return text


_TIMES_WORD = {"hi-IN": "गुना", "mr-IN": "पट"}


def _indic(text: str, language: str) -> str:
    text = _CODE.sub(_spell_code, text)
    text = _PHONE.sub(lambda m: " ".join(d for d in m.group(0) if d.isdigit()), text)
    times = _TIMES_WORD.get(language, "X")
    text = re.sub(r"(\d)\s?[xX]\b", rf"\1 {times}", text)        # 10X -> 10 गुना
    text = re.sub(r"(\d)-(?=[^\W\d_])", r"\1 ", text)              # 10-digit -> 10 digit
    text = re.sub(r"(\d)%", r"\1 %", text)
    return text


def speakable(text: str, language: str = "en-IN") -> str:
    """The words the voice should say for `text` in `language`."""
    if not text:
        return text
    return _english(text) if language == "en-IN" else _indic(text, language)
