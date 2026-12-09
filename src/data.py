"""Data loading and the fixed validation split.

The split is created once (10 rows per skill, seed 42) and stored in data_split/val_ids.txt,
so every experiment in the project uses exactly the same validation rows.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("HW4_DATA_DIR", ROOT / "data"))  # local symlink, or Kaggle input dir
SPLIT_DIR = ROOT / "data_split"
VAL_IDS_PATH = SPLIT_DIR / "val_ids.txt"

VAL_PER_SKILL = 10
SEED = 42
JSON_COLS = ("steps", "hints", "typical_errors")


def set_data_dir(path: str | Path) -> None:
    """Point loaders at another folder (e.g. /kaggle/input/<competition> on Kaggle)."""
    global DATA_DIR
    DATA_DIR = Path(path)


def load_train() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "train.csv", dtype=str, keep_default_na=False)
    for col in JSON_COLS:
        df[col] = df[col].map(json.loads)
    return df


def load_test() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False)


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str, keep_default_na=False)


def make_val_ids(train: pd.DataFrame, per_skill: int = VAL_PER_SKILL, seed: int = SEED) -> list[str]:
    val = train.groupby("skill", group_keys=False).sample(n=per_skill, random_state=seed)
    return sorted(val["id"])


def get_split(train: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (val, pool). Creates the id file on first call, reads it afterwards."""
    train = load_train() if train is None else train
    if not VAL_IDS_PATH.exists():
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        VAL_IDS_PATH.write_text("\n".join(make_val_ids(train)) + "\n")
    val_ids = set(VAL_IDS_PATH.read_text().split())
    is_val = train["id"].isin(val_ids)
    return train[is_val].reset_index(drop=True), train[~is_val].reset_index(drop=True)


def test_skill_weights(test: pd.DataFrame | None = None) -> pd.Series:
    """Share of each skill in test.csv, used for the test-weighted accuracy."""
    test = load_test() if test is None else test
    return test["skill"].value_counts(normalize=True)
