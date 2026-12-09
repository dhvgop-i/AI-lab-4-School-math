"""Verify teacher (Qwen3-4B) solutions on the train pool and pick few-shot examples.

  python -m src.build_fewshot --cot runs/teacher/qwen__TCOT.jsonl --pot runs/teacher/qwen__TPOT.jsonl

Writes
  runs/teacher/verified.jsonl : every teacher sample whose answer equals the gold answer
                                (CoT: the 'Відповідь:' line; PoT: the value of the executed code)
  runs/fewshot.json           : {fmt: {skill: [{id, statement, solution}, ...]}} for P3/P5
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.answers import canonical  # noqa: E402
from src.evaluate import load_cache  # noqa: E402

MAX_SHOTS, MAX_LEN = 5, 700


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # the teacher sometimes copies the template literally: "Відповідь: <42>" -> "Відповідь: 42"
    return re.sub(r"(Відповідь:\s*)<\s*([^<>\n]+?)\s*>", r"\1\2", text)


def verify(cache_path: Path, strategy: str, pool) -> list[dict]:
    gold = pool.set_index("id")
    cache = load_cache(cache_path)
    out = []
    for r in cache.itertuples():
        g = gold.loc[r.id]
        text = clean(r.text)
        if canonical(text, strategy, g.statement) == g.answer:
            out.append({"id": r.id, "skill": g.skill, "statement": g.statement, "answer": g.answer,
                        "fmt": "cot" if strategy == "TCOT" else "pot", "sample": r.sample, "solution": text})
    n_ids = cache["id"].nunique()
    ok_ids = len({o["id"] for o in out})
    print(f"{strategy}: {len(out)}/{len(cache)} samples correct; {ok_ids}/{n_ids} problems have >=1 correct")
    return out


def pick(verified: list[dict], seed: int = 0) -> dict:
    by_skill: dict[str, dict[str, dict]] = {}
    for v in verified:                      # one (first) correct solution per problem
        by_skill.setdefault(v["skill"], {}).setdefault(v["id"], v)
    rng = random.Random(seed)
    shots = {}
    for skill, per_id in sorted(by_skill.items()):
        cands = sorted((v for v in per_id.values() if len(v["solution"]) <= MAX_LEN), key=lambda v: v["id"])
        rng.shuffle(cands)
        shots[skill] = [{k: v[k] for k in ("id", "statement", "solution")} for v in cands[:MAX_SHOTS]]
    return shots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cot", default="runs/teacher/qwen__TCOT.jsonl")
    ap.add_argument("--pot", default="runs/teacher/qwen__TPOT.jsonl")
    ap.add_argument("--out-dir", default="runs")
    args = ap.parse_args()
    _, pool = data.get_split()
    verified, fewshot = [], {}
    for fmt, path, strategy in (("cot", args.cot, "TCOT"), ("pot", args.pot, "TPOT")):
        if Path(path).exists():
            v = verify(Path(path), strategy, pool)
            verified += v
            fewshot[fmt] = pick(v)
            short = [s for s, x in fewshot[fmt].items() if len(x) < 3]
            print(f"{fmt}: skills with <3 examples: {short or 'none'}")
    out = Path(args.out_dir)
    (out / "teacher").mkdir(parents=True, exist_ok=True)
    with (out / "teacher" / "verified.jsonl").open("w") as f:
        for v in verified:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    (out / "fewshot.json").write_text(json.dumps(fewshot, ensure_ascii=False, indent=1))
    print(f"wrote {out / 'fewshot.json'} and {len(verified)} verified solutions")


if __name__ == "__main__":
    main()
