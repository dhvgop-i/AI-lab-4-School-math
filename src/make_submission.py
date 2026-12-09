"""Build a Kaggle submission CSV from a test-set generation cache, with format checks.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.evaluate import load_cache, predictions  # noqa: E402

CANONICAL = re.compile(r"-?\d+|-?\d+\.\d*[1-9]|-?\d+/\d+")


def build(cache_path: str | Path) -> tuple:
    test = data.load_test()
    preds = predictions(load_cache(cache_path), test.set_index("id")["statement"]).set_index("id")
    sub = data.load_sample_submission()[["id"]].copy()
    sub["answer"] = sub["id"].map(preds["pred"]).fillna("0")
    stats = {
        "rows": len(sub),
        "missing_generations": int((~sub["id"].isin(preds.index)).sum()),
        "garbled": int(preds["garbled"].sum()),
        "zeros": int((sub["answer"] == "0").sum()),
    }
    return sub, stats


def check(sub) -> None:
    sample = data.load_sample_submission()
    assert list(sub.columns) == ["id", "answer"], sub.columns
    assert len(sub) == len(sample) == 3561, len(sub)
    assert sub["id"].is_unique and (sub["id"].values == sample["id"].values).all(), "id order mismatch"
    bad = sub[~sub["answer"].map(lambda a: bool(CANONICAL.fullmatch(a)))]
    assert bad.empty, bad.head()
    fr = sub[sub["answer"].str.contains("/")]["answer"]
    from math import gcd
    assert all(gcd(*map(int, a.lstrip("-").split("/"))) == 1 for a in fr), "unreduced fraction"


if __name__ == "__main__":
    cache, out = sys.argv[1], sys.argv[2]
    sub, stats = build(cache)
    check(sub)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"wrote {out}: {stats}")
