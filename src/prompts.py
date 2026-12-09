"""Prompt templates (Ukrainian). Each strategy maps a problem row (dict with id, skill, statement)
to chat messages.

Gemma 3 has no system role, so all instructions go into the user turn(s).
Few-shot examples (P3, P5) are solutions written by the open teacher model Qwen3-4B and kept only
if their answer matched the gold answer (see src/build_fewshot.py); no example is hand-written.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
ANSWER_LINE = "Відповідь: <число>"
K_SHOT = 3

# Model ids. unsloth/gemma-3-4b-it has byte-identical safetensors to google/gemma-3-4b-it
# (sha256 checked); it is used on Kaggle because it is not gated.
MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen": "Qwen/Qwen3-4B",
}
KAGGLE_MODEL_IDS = {**MODELS, "gemma": "unsloth/gemma-3-4b-it"}

# ---------------------------------------------------------------- instruction texts
COT = ("Розв'яжи математичну задачу. Міркуй крок за кроком, а в останньому рядку напиши "
       f"відповідь у форматі:\n{ANSWER_LINE}\n\nЗадача: {{statement}}")
DIRECT = ("Розв'яжи математичну задачу. Не пиши пояснень, напиши лише один рядок у форматі:\n"
          f"{ANSWER_LINE}\n\nЗадача: {{statement}}")
POT = ("Розв'яжи математичну задачу за допомогою Python. Спочатку коротко (1–3 речення) поясни, "
       "які дії потрібно виконати. Потім напиши код у блоці ```python ... ```, який обчислює "
       "відповідь і зберігає її у змінній answer. Використовуй лише числа, дії +, -, *, /, //, %, ** "
       "та функції gcd, lcm, round, Fraction; десяткові дроби записуй з крапкою. Після коду напиши "
       f"останній рядок у форматі:\n{ANSWER_LINE}\n\nЗадача: {{statement}}")
PLAN = ("Розв'яжи математичну задачу. Спершу коротко склади план: які дії і в якому порядку треба "
        "виконати. Потім виконай план крок за кроком, уважно перевіряючи кожне обчислення. "
        f"В останньому рядку напиши відповідь у форматі:\n{ANSWER_LINE}\n\nЗадача: {{statement}}")
TEACHER_COT = ("Розв'яжи математичну задачу для учня 5 класу. Пиши українською, коротко і чітко: "
               "2–5 кроків, кожне обчислення записуй явно. В останньому рядку напиши відповідь у "
               f"форматі:\n{ANSWER_LINE}\n\nЗадача: {{statement}}")


def _user(template: str, statement: str) -> dict:
    return {"role": "user", "content": template.format(statement=statement)}


# ---------------------------------------------------------------- few-shot examples
@lru_cache(maxsize=None)
def load_fewshot() -> dict:
    path = Path(os.environ.get("HW4_FEWSHOT", ROOT / "runs" / "fewshot.json"))
    return json.loads(path.read_text()) if path.exists() else {}


def _few_shot(fmt: str, template: str, row: dict) -> list[dict]:
    shots = [s for s in load_fewshot().get(fmt, {}).get(row["skill"], []) if s["id"] != row["id"]][:K_SHOT]
    msgs = []
    for s in shots:
        msgs += [_user(template, s["statement"]), {"role": "assistant", "content": s["solution"]}]
    return msgs + [_user(template, row["statement"])]


# ---------------------------------------------------------------- strategies
STRATEGIES: dict[str, Callable[[dict], list[dict]]] = {
    "P1": lambda r: [_user(DIRECT, r["statement"])],          # direct answer, zero-shot
    "P2": lambda r: [_user(COT, r["statement"])],             # zero-shot chain-of-thought
    "P3": lambda r: _few_shot("cot", COT, r),                 # few-shot CoT (same skill)
    "P4": lambda r: [_user(POT, r["statement"])],             # tool use: model writes Python
    "P5": lambda r: _few_shot("pot", POT, r),                 # few-shot tool use
    "P7": lambda r: [_user(PLAN, r["statement"])],            # plan-then-solve
    "TCOT": lambda r: [_user(TEACHER_COT, r["statement"])],   # teacher (Qwen3) CoT
    "TPOT": lambda r: [_user(POT, r["statement"])],           # teacher (Qwen3) PoT, same format as P4
}
# strategies whose answer is taken from the executed code (fallback: the "Відповідь:" line)
CODE_STRATEGIES = {"P4", "P5", "TPOT"}
STRATEGY_NAMES = {
    "P1": "direct", "P2": "zero-shot CoT", "P3": "few-shot CoT", "P4": "tool use (PoT)",
    "P5": "few-shot tool use", "P7": "plan-then-solve",
}
