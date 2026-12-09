"""Majority vote over several models' answers (one greedy answer per model and problem).

    python -m src.vote_models --split val  gemma-ftB mamay-ftB gemma-ftA
    python -m src.vote_models --split test gemma-ftB mamay-ftB gemma-ftA --out submissions/sub06_vote.csv

Caches: runs/<split>/<name>__P4__hf_fp32.jsonl. The answer given by most models wins; when there is
no majority (all answers differ) the FIRST model's answer is kept, so list the strongest model first.
Garbled answers do not vote. Only the models' own answers are used: nothing is computed by hand.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.evaluate import load_cache, predictions  # noqa: E402


def model_preds(names: list[str], split: str, statements: pd.Series) -> pd.DataFrame:
    """One column of canonical answers per model ('' = garbled), indexed by problem id."""
    cols = {}
    for n in names:
        p = predictions(load_cache(ROOT / f"runs/{split}/{n}__P4__hf_fp32.jsonl"), statements).set_index("id")
        cols[n] = p["pred"].where(~p["garbled"], "")
    return pd.DataFrame(cols).reindex(statements.index).fillna("")


def majority(row: pd.Series) -> str:
    votes = Counter(a for a in row if a)
    if not votes:
        return "0"
    best, n = votes.most_common(1)[0]
    first = row.iloc[0]
    return best if n > 1 or not first else first


def vote(names: list[str], split: str) -> pd.DataFrame:
    frame = data.get_split()[0] if split == "val" else data.load_test()
    df = model_preds(names, split, frame.set_index("id")["statement"])
    df["vote"] = df.apply(majority, axis=1)
    df["agree"] = df[names].nunique(axis=1).map({1: "all", 2: "2 of 3"}).fillna("none")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out")
    args = ap.parse_args()
    df = vote(args.names, args.split)
    print("agreement:", df["agree"].value_counts().to_dict())
    print("vote differs from first model:", int((df["vote"] != df[args.names[0]]).sum()))
    if args.split == "val":
        gold = data.get_split()[0].set_index("id")["answer"]
        for c in args.names + ["vote"]:
            print(f"{c:12s} val acc {(df[c] == gold.reindex(df.index)).mean():.4f}")
    if args.out:
        from src.make_submission import check
        sub = data.load_sample_submission()[["id"]].copy()
        sub["answer"] = sub["id"].map(df["vote"]).fillna("0")
        check(sub)
        sub.to_csv(args.out, index=False)
        print(f"wrote {args.out}: zeros={int((sub.answer == '0').sum())}")


if __name__ == "__main__":
    main()
