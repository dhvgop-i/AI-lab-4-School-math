"""Turn free-form model output into the canonical answer string.

Canonical format (competition rules):
  integer  -> 1220
  decimal  -> 17.7   (dot, no trailing zeros)
  fraction -> 9/10   (lowest terms)

Which of decimal / fraction to use for a non-integer value is a *format* decision only.
Rule derived from train.csv (reproduces 100% of the 1,526 answers, see tests):
  the answer is written as a decimal iff the problem statement contains a decimal number
  (e.g. "41,15 : 100" -> 0.4115), otherwise as a reduced fraction ("926 : 1000" -> 463/500).
The value itself always comes from the model (or from the expression the model wrote).
"""
from __future__ import annotations

import re
from fractions import Fraction

_SPACES = "\u00a0\u202f\u2009 "
_MINUS = "\u2212\u2013\u2014"  # − – —

_ANSWER_RE = re.compile(r"(?:відповідь|answer)\s*[:：]?\s*(.*)", re.IGNORECASE)
_FRAC_LATEX = re.compile(r"(-?)\\d?frac\{\s*(\d+)\s*\}\{\s*(\d+)\s*\}")
_NUM = r"\d{1,3}(?:[ \u00a0\u202f\u2009]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_TOKEN_RE = re.compile(
    rf"(?P<sign>-)?\s*(?:"
    rf"(?P<mixed_w>\d+)\s+(?P<mixed_n>\d+)\s*/\s*(?P<mixed_d>\d+)"   # 2 1/2
    rf"|(?P<num>\d+)\s*/\s*(?P<den>\d+)"                            # 9/10
    rf"|(?P<dec>{_NUM})"                                            # 1 220 / 17,7 / 3.5
    rf")"
)
_DECIMAL_IN_STATEMENT = re.compile(r"\d,\d")


def _clean(text: str) -> str:
    for ch in _MINUS:
        text = text.replace(ch, "-")
    text = _FRAC_LATEX.sub(lambda m: f"{m.group(1)}{m.group(2)}/{m.group(3)}", text)
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    text = text.replace("**", "").replace("$", "").replace("\\,", "").replace("\\ ", " ")
    return text


def _token_to_fraction(m: re.Match) -> Fraction:
    sign = -1 if m.group("sign") else 1
    if m.group("mixed_w"):
        w, n, d = (int(m.group(k)) for k in ("mixed_w", "mixed_n", "mixed_d"))
        if d == 0:
            raise ZeroDivisionError
        return sign * (w + Fraction(n, d))
    if m.group("num"):
        d = int(m.group("den"))
        if d == 0:
            raise ZeroDivisionError
        return sign * Fraction(int(m.group("num")), d)
    raw = m.group("dec")
    for ch in _SPACES:
        raw = raw.replace(ch, "")
    return sign * Fraction(raw.replace(",", "."))


def parse_number(text: str, last: bool = False) -> Fraction | None:
    """Parse the first (or last) number-like token in text into an exact Fraction."""
    matches = list(_TOKEN_RE.finditer(_clean(text)))
    if not matches:
        return None
    for m in (reversed(matches) if last else matches):
        try:
            return _token_to_fraction(m)
        except (ZeroDivisionError, ValueError):
            continue
    return None


def extract_answer(text: str) -> Fraction | None:
    """Value after the last 'Відповідь:' marker; falls back to the last number in the text."""
    text = _clean(text or "")
    hits = [m.group(1) for m in _ANSWER_RE.finditer(text)]
    for segment in reversed(hits):
        segment = segment.split("\n")[0]
        value = parse_number(segment)
        if value is not None:
            return value
    return parse_number(text, last=True)


def wants_decimal(statement: str) -> bool:
    return bool(_DECIMAL_IN_STATEMENT.search(statement or ""))


def _as_finite_decimal(value: Fraction) -> str | None:
    d = value.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return None  # e.g. 1/3 has no finite decimal form
    k = 0
    while (value * 10**k).denominator != 1:
        k += 1
    sign = "-" if value < 0 else ""
    digits = str(abs(value.numerator * 10**k // value.denominator)).rjust(k + 1, "0")
    return f"{sign}{digits[:-k]}.{digits[-k:]}"


def to_canonical(value: Fraction | None, statement: str = "") -> str:
    """Format an exact value. None (no answer) becomes '0' so the row is still present."""
    if value is None:
        return "0"
    if value.denominator == 1:
        return str(value.numerator)
    if wants_decimal(statement):
        dec = _as_finite_decimal(value)
        if dec is not None:
            return dec
    return f"{value.numerator}/{value.denominator}"


def normalize_output(text: str, statement: str = "") -> str:
    return to_canonical(extract_answer(text), statement)
