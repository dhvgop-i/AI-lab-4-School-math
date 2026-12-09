"""Build SFT data (chat format) from verified Qwen3-4B tool-use (PoT) solutions.

    python -m src.build_sft                      # writes runs/sft/A.jsonl (+ B.jsonl if the synth cache exists)
    python -m src.build_sft --full               # writes runs/sft/A_full.jsonl, B_full.jsonl

A = train POOL problems only (val is never used); B = A + our synthetic problems.
--full (final refit, after all model choices were made on val): A_full = pool + val problems, B_full = A_full +
the same synthetic problems; the val teacher samples come from runs/teacher/qwen__TPOT_val.jsonl.
A teacher sample is kept only if BOTH its executed Python code and its final "Відповідь:" line equal
the reference answer (gold for pool, the generator's exact answer for synthetic problems).
User turn = the exact P4 prompt used at inference; assistant turn = the teacher's solution.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.build_fewshot import clean  # noqa: E402
from src.evaluate import load_cache  # noqa: E402
from src.executor import code_answer, extract_code  # noqa: E402
from src.normalize import extract_answer, to_canonical  # noqa: E402
from src.prompts import STRATEGIES  # noqa: E402

MAX_LEN = 900  # characters of the solution


def strict_ok(text: str, statement: str, answer: str) -> bool:
    c, t = code_answer(text), extract_answer(text)
    return (c is not None and t is not None and to_canonical(c, statement) == answer
            and to_canonical(t, statement) == answer)


def collect(cache_path: Path, problems: pd.DataFrame, source: str, per_problem: int) -> tuple[list[dict], dict]:
    gold = problems.set_index("id")
    cache = load_cache(cache_path)
    cache = cache[cache.id.isin(gold.index)]
    out, kept_ids = [], {}
    for r in cache.sort_values(["id", "sample"]).itertuples():
        g = gold.loc[r.id]
        text = clean(r.text or "")
        if len(text) > MAX_LEN or not strict_ok(text, g.statement, g.answer):
            continue
        code = re.sub(r"\s+", " ", extract_code(text) or "")
        seen = kept_ids.setdefault(r.id, set())
        if code in seen or len(seen) >= per_problem:
            continue
        seen.add(code)
        row = {"id": r.id, "skill": g.skill, "statement": g.statement}
        out.append({"id": r.id, "skill": g.skill, "source": source, "answer": g.answer,
                    "messages": STRATEGIES["P4"](row) + [{"role": "assistant", "content": text}]})
    stats = {"problems": int(problems.id.nunique()), "teacher_samples": int(len(cache)),
             "problems_with_verified_solution": len(kept_ids), "examples": len(out)}
    return out, stats


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-cache", default="runs/teacher/qwen__TPOT.jsonl")
    ap.add_argument("--synth-cache", default="runs/teacher/qwen__TPOT_synth.jsonl")
    ap.add_argument("--synth", default="runs/synth/problems.jsonl")
    ap.add_argument("--val-cache", default="runs/teacher/qwen__TPOT_val.jsonl")
    ap.add_argument("--full", action="store_true", help="also use the val problems (final refit)")
    ap.add_argument("--out-dir", default="runs/sft")
    args = ap.parse_args()
    out = Path(args.out_dir)
    val, pool = data.get_split()
    sfx = "_full" if args.full else ""
    a, stats = collect(Path(args.pool_cache), pool, "pool", per_problem=2)
    report = {"A" + sfx: {"pool": stats}}
    if args.full:
        v, vstats = collect(Path(args.val_cache), val, "val", per_problem=2)
        a += v
        report["A" + sfx]["val"] = vstats
    write(a, out / f"A{sfx}.jsonl")
    print(f"A{sfx}: {report['A' + sfx]}")
    if Path(args.synth_cache).exists():
        synth = pd.read_json(args.synth, lines=True, dtype={"answer": str})
        s, sstats = collect(Path(args.synth_cache), synth, "synth", per_problem=1)
        write(a + s, out / f"B{sfx}.jsonl")
        report["synth"] = sstats
        report["B" + sfx] = {"examples": len(a) + len(s)}
        print(f"synth: {sstats}")
    per_skill = pd.DataFrame([{"skill": r["skill"], "source": r["source"]} for r in a]).value_counts()
    report["A_per_skill"] = {f"{k[0]}/{k[1]}": int(v) for k, v in per_skill.items()}
    (out / f"stats{sfx}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
