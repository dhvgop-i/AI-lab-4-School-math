"""Single place that turns one generated text into a canonical answer for a given strategy."""
from __future__ import annotations

from fractions import Fraction

from src.executor import code_answer, extract_code
from src.normalize import extract_answer, to_canonical
from src.prompts import CODE_STRATEGIES


def answer_value(text: str, strategy: str) -> tuple[Fraction | None, str]:
    """Return (value, source) where source is 'code', 'text' or 'none'."""
    if strategy in CODE_STRATEGIES:
        v = code_answer(text)
        if v is not None:
            return v, "code"
    v = extract_answer(text)
    return v, ("text" if v is not None else "none")


def canonical(text: str, strategy: str, statement: str) -> str:
    return to_canonical(answer_value(text, strategy)[0], statement)


def code_failed(text: str, strategy: str) -> bool:
    """True if a code strategy produced code that could not be executed (or no code at all)."""
    return strategy in CODE_STRATEGIES and (extract_code(text) is None or code_answer(text) is None)
