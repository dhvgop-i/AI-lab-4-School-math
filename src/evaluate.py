"""Scoring and error analysis of generation caches.

Accuracy is reported two ways:
  acc_uniform        - plain mean over validation rows (10 per skill)
  acc_test_weighted  - per-skill accuracy weighted by the skill shares in test.csv (closer to leaderboard)
With several samples per problem (self-consistency) the prediction is the majority vote over the
canonical answers of non-garbled samples (ties -> the answer seen first).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src import data
from src.answers import answer_value, code_failed
from src.normalize import to_canonical


def load_cache(path: str | Path) -> pd.DataFrame:
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def is_garbled(text: str, value) -> bool:
    """Empty output, no answer found, or a degenerate repetition loop."""
    t = (text or "").strip()
    if not t or value is None:
        return True
    return bool(re.search(r"(.{8,40}?)\1{5,}", t, flags=re.S))


def per_sample(cache: pd.DataFrame, statements: pd.Series) -> pd.DataFrame:
    cache = cache.copy()
    strategy = cache.get("strategy", pd.Series("P2", index=cache.index)).fillna("P2")
    vals = [answer_value(t, s) for t, s in zip(cache["text"], strategy)]
    cache["statement"] = cache["id"].map(statements)
    cache["pred"] = [to_canonical(v, st) for (v, _), st in zip(vals, cache["statement"])]
    cache["source"] = [src for _, src in vals]
    cache["garbled"] = [is_garbled(t, v) for t, (v, _) in zip(cache["text"], vals)]
    cache["code_failed"] = [code_failed(t, s) for t, s in zip(cache["text"], strategy)]
    return cache


def vote(g: pd.DataFrame, k: int | None = None) -> pd.Series:
    g = g.sort_values("sample")
    if k is not None:
        g = g.head(k)
    valid = g.loc[~g["garbled"], "pred"]
    pred = Counter(valid).most_common(1)[0][0] if len(valid) else "0"
    return pd.Series({"pred": pred, "garbled": bool(g["garbled"].all()), "code_failed": bool(g["code_failed"].all()),
                      "n_tokens": g["n_tokens"].mean(), "text": g["text"].iloc[0], "n_samples": len(g)})


def predictions(cache: pd.DataFrame, statements: pd.Series, k: int | None = None) -> pd.DataFrame:
    s = per_sample(cache, statements)
    return s.groupby("id").apply(lambda g: vote(g, k), include_groups=False).reset_index()


def summarize(df: pd.DataFrame) -> dict:
    per_skill = df.groupby("skill")["correct"].mean()
    w = data.test_skill_weights().reindex(per_skill.index).fillna(0)
    return {
        "n": len(df),
        "missing": int(df["text"].isna().sum()),
        "acc_uniform": float(df["correct"].mean()),
        "acc_test_weighted": float((per_skill * w).sum() / w.sum()),
        "garbled_rate": float(df["garbled"].dropna().astype(float).mean()),
        "code_fail_rate": float(df["code_failed"].dropna().astype(float).mean()),
        "mean_tokens": float(df["n_tokens"].mean()),
        "per_skill": per_skill,
        "rows": df,
    }


def score(cache_path: str | Path, gold: pd.DataFrame | None = None, k: int | None = None) -> dict:
    gold = data.get_split()[0] if gold is None else gold
    preds = predictions(load_cache(cache_path), gold.set_index("id")["statement"], k)
    df = gold.merge(preds, on="id", how="left")
    df["pred"] = df["pred"].fillna("0")
    df["correct"] = df["pred"] == df["answer"]
    return summarize(df)


def error_category(row) -> str:
    """Why a validation answer is wrong (row from score()['rows'])."""
    if row["correct"]:
        return "correct"
    if row.get("garbled", False):
        return "no answer / garbled"
    typical = {str(e["value"]): e["id"] for e in (row.get("typical_errors") or [])}
    if row["pred"] in typical:
        return f"typical: {typical[row['pred']]}"
    if row.get("code_failed", False) and row.get("strategy_is_code", False):
        return "code failed"
    return "other wrong value"


def error_table(rows: pd.DataFrame, is_code: bool = False) -> pd.Series:
    rows = rows.assign(strategy_is_code=is_code)
    return rows.apply(error_category, axis=1).value_counts()
