"""Generate synthetic problems by re-sampling the numbers of train-POOL statements (never val/test).

    python -m src.synth.generate --per-skill 200 --out runs/synth/problems.jsonl

For every pool statement whose wording the skill's answer function handles correctly (it must
reproduce the gold answer on every pool row with the same template), new numbers are drawn:
  * integers keep their digit count and their Ukrainian plural class (1 / 2-4 / 5+), so
    "3 стільці" / "5 стільців" stay grammatical;
  * decimals keep the digits before and after the comma;
  * a few positions stay fixed per skill (e.g. the power of ten in D-MUL10, the divisor in N-DIVTEST).
The new problem is kept only if its exact answer has the same type as the original (integer /
decimal / fraction), is positive (and not a degenerate 1), the order between its numbers is the same
as in the original (for up to 4 numbers), and the statement does not equal any val/test/pool statement.
The answer is written in the canonical format by src.normalize. A teacher model later re-solves
every synthetic problem and only problems where it agrees with this answer are used for training.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.normalize import to_canonical  # noqa: E402
from src.synth.solvers import NUM_RE, solve  # noqa: E402

FIXED = {  # skill -> number positions (in statement order) that are never re-sampled; -1 = last
    "D-MUL10": {1}, "N-DIVTEST": {-1}, "P-PCT": {"pct"}, "N-DIVREM": set(),
}
MAX_TRIES = 400


def kind(ans: str) -> str:
    return "fraction" if "/" in ans else "decimal" if "." in ans else "integer"


def template(statement: str) -> str:
    return NUM_RE.sub("#", statement)


def plural_class(n: int) -> int:
    if n % 10 == 1 and n % 100 != 11:
        return 1
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return 2
    return 5


def new_int(old: str, rng: random.Random) -> str:
    n, d = int(old), len(old)
    lo, hi = (0 if d == 1 else 10 ** (d - 1)), 10**d - 1
    if n >= 1 and lo == 0:
        lo = 1
    for _ in range(50):
        x = rng.randint(lo, hi)
        if plural_class(x) == plural_class(n):
            return str(x)
    return old


def new_dec(old: str, rng: random.Random) -> str:
    whole, frac = old.split(",")
    w = new_int(whole, rng) if len(whole) > 1 or whole != "0" else "0"
    f = "".join(str(rng.randint(0, 9)) for _ in frac[:-1]) + str(rng.randint(1, 9))  # no trailing zero
    return f"{w},{f}"


def resample(statement: str, skill: str, rng: random.Random) -> str:
    tokens = list(NUM_RE.finditer(statement))
    fixed = {i % len(tokens) for i in FIXED.get(skill, set()) if isinstance(i, int)}
    out, last = [], 0
    for i, m in enumerate(tokens):
        old = m.group(0)
        keep = i in fixed or ("pct" in FIXED.get(skill, set()) and statement[m.end():m.end() + 1] == "%")
        new = old if keep else (new_dec(old, rng) if "," in old else new_int(old, rng))
        out += [statement[last:m.start()], new]
        last = m.end()
    out.append(statement[last:])
    return "".join(out)


def same_order(old: str, new: str) -> bool:
    """With up to 4 numbers keep every pairwise order (proper fractions stay proper, "the first path is
    longer" stays true, ...)."""
    a = [float(x.replace(",", ".")) for x in NUM_RE.findall(old)]
    b = [float(x.replace(",", ".")) for x in NUM_RE.findall(new)]
    if len(a) > 4:
        return True
    return all((a[i] > a[j]) == (b[i] > b[j]) and (a[i] == a[j]) == (b[i] == b[j])
               for i in range(len(a)) for j in range(len(a)) if i != j)


def valid_templates(pool) -> set[tuple[str, str]]:
    """(skill, template) pairs whose answer function reproduces gold on ALL pool rows of that template."""
    ok = {}
    for r in pool.itertuples():
        key = (r.skill, template(r.statement))
        v = solve(r.skill, r.statement)
        good = v is not None and to_canonical(v, r.statement) == r.answer
        ok[key] = ok.get(key, True) and good
    return {k for k, v in ok.items() if v}


def generate(per_skill: int, seed: int = 42) -> tuple[list[dict], dict]:
    train, test = data.load_train(), data.load_test()
    val, pool = data.get_split(train)
    good = valid_templates(pool)
    forbidden = set(val.statement) | set(test.statement) | set(pool.statement)
    rng = random.Random(seed)
    out, seen, stats = [], set(), Counter()
    for skill, g in pool.groupby("skill"):
        rows = [r for r in g.itertuples() if (skill, template(r.statement)) in good]
        stats[f"templates_used/{skill}"] = len({template(r.statement) for r in rows})
        made, tries = 0, 0
        while made < per_skill and tries < per_skill * MAX_TRIES:
            tries += 1
            src = rows[tries % len(rows)]
            st = resample(src.statement, skill, rng)
            if st in seen:
                continue
            seen.add(st)
            if st in forbidden:
                stats["dropped_equal_to_val_test_pool"] += 1
                continue
            if not same_order(src.statement, st):
                continue
            v = solve(skill, st)
            if v is None or v <= 0:
                continue
            ans = to_canonical(v, st)
            if kind(ans) != kind(src.answer) or (kind(ans) == "decimal" and len(ans.split(".")[1]) > 6):
                continue
            if ans == "1" and src.answer != "1":   # degenerate, e.g. gcd of co-prime numbers
                continue
            out.append({"id": f"syn{len(out):05d}", "skill": skill, "statement": st, "answer": ans,
                        "source_id": src.id})
            made += 1
        stats[f"made/{skill}"] = made
    return out, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-skill", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/synth/problems.jsonl")
    args = ap.parse_args()
    rows, stats = generate(args.per_skill, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out.parent / "generate_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"wrote {len(rows)} problems to {out}")
    print({k: v for k, v in stats.items() if not k.startswith("templates_used")})


if __name__ == "__main__":
    main()
