"""Per-skill answer functions used ONLY to label our own synthetic training problems.

They are never applied to test.csv (the rules forbid code that answers test problems without the model).
Each function parses a statement of one skill and returns the exact answer as a Fraction, or None when
it does not recognise the wording. `src/synth/generate.py` uses a pool template for synthesis only if
the function reproduces the gold answer on every pool row with that template.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

from src.executor import run_code

NUM_RE = re.compile(r"\d+(?:,\d+)?")


def nums(statement: str) -> list[Fraction]:
    return [Fraction(x.replace(",", ".")) for x in NUM_RE.findall(statement)]


def has(statement: str, *words: str) -> bool:
    s = statement.lower()
    return any(w in s for w in words)


def school_round(x: Fraction, step: int) -> Fraction:
    return Fraction(math.floor(x / step + Fraction(1, 2)) * step)


# ---------------------------------------------------------------- expressions ("Обчисли: ...")
_SUP = {"²": "**2", "³": "**3", "⁴": "**4", "⁵": "**5"}


def calc(statement: str):
    m = re.match(r"Обчисли:\s*(.+)$", statement.strip())
    if not m:
        return None
    expr = m.group(1).replace(",", ".").replace("×", "*").replace(":", "/")
    for k, v in _SUP.items():
        expr = expr.replace(k, v)
    if not re.fullmatch(r"[\d.\s+\-*/()]+", expr):
        return None
    return run_code(expr, sandbox=False)


# ---------------------------------------------------------------- units
LEN = {"мм": 1, "міліметр": 1, "см": 10, "сантиметр": 10, "дм": 100, "дециметр": 100,
       "м": 1000, "метр": 1000, "км": 1_000_000, "кілометр": 1_000_000}
MASS = {"г": 1, "грам": 1, "кг": 1000, "кілограм": 1000, "ц": 100_000, "центнер": 100_000,
        "т": 1_000_000, "тонн": 1_000_000}
TIME = {"с": 1, "секунд": 1, "хв": 60, "хвилин": 60, "год": 3600, "годин": 3600}


def unit_factor(word: str, table: dict):
    word = word.lower().strip(".")
    if word in table:
        return table[word]
    for stem, f in sorted(table.items(), key=lambda kv: -len(kv[0])):
        if len(stem) > 2 and word.startswith(stem):
            return f
    return None


def units(statement: str, table: dict):
    m = re.match(r"Переведи (\d+(?:,\d+)?) (\S+) у (\S+?)\.?$", statement.strip())
    if m:
        a, u1, u2 = Fraction(m.group(1).replace(",", ".")), unit_factor(m.group(2), table), unit_factor(m.group(3), table)
        return None if None in (u1, u2) else a * u1 / u2
    m = re.match(r"Запиши в (\S+?): (\d+) (\S+) (\d+) (\S+?)\.?$", statement.strip())
    if m:
        u = [unit_factor(m.group(i), table) for i in (1, 3, 5)]
        return None if None in u else (int(m.group(2)) * u[1] + int(m.group(4)) * u[2]) / Fraction(u[0])
    return None


# ---------------------------------------------------------------- skills
def avg(s):
    n = nums(s)
    return sum(n) / len(n) if n else None


def eq(s):
    m = re.search(r"рівняння:\s*(.+?)\s*=\s*(\d+)", s)
    if not m:
        return None
    lhs, b = m.group(1).replace(" ", ""), Fraction(m.group(2))
    for pat, f in [(r"x\+(\d+)", lambda a: b - a), (r"(\d+)\+x", lambda a: b - a), (r"x-(\d+)", lambda a: b + a),
                   (r"(\d+)-x", lambda a: a - b), (r"x:(\d+)", lambda a: b * a), (r"(\d+):x", lambda a: a / b),
                   (r"x×(\d+)", lambda a: b / a), (r"(\d+)×x", lambda a: b / a)]:
        mm = re.fullmatch(pat, lhs)
        if mm:
            return f(Fraction(mm.group(1)))
    return None


def f_mixed(s):
    m = re.search(r"(\d+)/(\d+)", s)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if has(s, "цілу частину"):
        return Fraction(a // b)
    if has(s, "дробова частина"):
        return Fraction(a % b, b)
    return None


def f_reduce(s):
    m = re.search(r"(\d+)/(\d+)", s)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    g = math.gcd(a, b)
    if g == 1:
        return None
    if has(s, "найбільше число"):
        return Fraction(g)
    if has(s, "чисельник"):
        return Fraction(a // g)
    if has(s, "знаменник"):
        return Fraction(b // g)
    return None


def g_area(s):
    (a,) = nums(s)
    r = math.isqrt(int(a))
    return Fraction(r) if a.denominator == 1 and r * r == a else None


def g_perim(s):
    (p,) = nums(s)
    return p / 4


def g_vol(s):
    n = nums(s)
    if has(s, "площа його основи") and len(n) == 2:
        return n[0] / n[1]
    if has(s, "куба") and len(n) == 1:
        return n[0] ** 3
    if len(n) == 3:
        return n[0] * n[1] * n[2]
    return None


def motion(s):
    n = nums(s)
    if has(s, "назустріч") and len(n) == 3:
        return (n[0] + n[1]) * n[2]
    if has(s, "долає") and len(n) == 2:
        return n[0] / n[1]
    if has(s, "весь шлях") and len(n) == 2:
        return n[1] / n[0]
    if has(s, "яку відстань") and len(n) == 2:
        return n[0] * n[1]
    return None


def divrem(s):
    a, b = nums(s)
    if has(s, "остачу"):
        return a % b
    if has(s, "неповну частку"):
        return Fraction(a // b)
    return None


def divtest(s):
    n = nums(s)
    d = n[-1]
    return Fraction(sum(1 for x in n[:-1] if x % d == 0))


def gcd_(s):
    a, b = map(int, nums(s))
    return Fraction(math.gcd(a, b))


def lcm_(s):
    a, b = map(int, nums(s))
    return Fraction(math.lcm(a, b))


def round_(s):
    (a,) = nums(s)
    for w, step in (("десятків", 10), ("сотень", 100), ("тисяч", 1000)):
        if has(s, f"до {w}"):
            return school_round(a, step)
    return None


def pct(s):
    n = nums(s)
    if len(n) != 2:
        return None
    m = re.search(r"(\d+)%", s)
    p = Fraction(m.group(1))
    other = n[1] if n[0] == p and s.find(m.group(0)) < s.find(str(n[1]).replace(".", ",")) else n[0]
    if has(s, "і це", "становлять"):
        return other * 100 / p          # the whole from its part
    return other * p / 100              # a part of the whole


WORD1 = [  # (keywords that must all occur, formula over the two numbers)
    (("на скільки",), lambda a, b: a - b),   # "first is longer/heavier/..." -> a > b (checked by the generator)
    (("залишилося",), lambda a, b: a - b),
    (("порівну",), lambda a, b: a / b),
    (("один зошит?",), lambda a, b: a / b),
    (("коштує один",), lambda a, b: a / b),
    (("скільки відер",), lambda a, b: a / b),
    (("скільки відрізків",), lambda a, b: a / b),
    (("у кожному",), lambda a, b: a * b),
    (("у кожній",), lambda a, b: a * b),
    (("один пакет",), lambda a, b: a * b),
    (("заплатити за",), lambda a, b: a * b),
    (("щодня",), lambda a, b: a * b),
    (("разом",), lambda a, b: a + b),
    (("з двох",), lambda a, b: a + b),
    (("ще",), lambda a, b: a + b),
    (("за цей рік",), lambda a, b: a + b),
]


def word1(s):
    n = nums(s)
    if len(n) != 2:
        return None
    for keys, f in WORD1:
        if all(has(s, k) for k in keys):
            return f(*n)
    return None


WORD2 = [
    (("спершу відрізали",), lambda a, b, c: a - b - c),
    (("уранці використали",), lambda a, b, c: a - b - c),
    (("додали ще", "використали"), lambda a, b, c: a + b - c),
    (("привезли ще", "продали"), lambda a, b, c: a + b - c),
    (("приїхало ще", "поїхало"), lambda a, b, c: a + b - c),
    (("порівну",), lambda a, b, c: (a + b) / c),
    (("вільними",), lambda a, b, c: a * b - c),
    (("продали",), lambda a, b, c: a * b - c),
    (("окремо",), lambda a, b, c: a * b + c),
    (("на полиці",), lambda a, b, c: a * b + c),
]


def word2(s):
    n = nums(s)
    if len(n) == 4:
        return n[0] * n[1] + n[2] * n[3]   # "a по b і c по d", "a год зі швидкістю b, c год зі швидкістю d"
    if len(n) != 3:
        return None
    for keys, f in WORD2:
        if all(has(s, k) for k in keys):
            return f(*n)
    return None


SOLVERS = {
    "AVG": avg, "D-ADD": calc, "D-SUB": calc, "D-MUL10": calc, "N-ADD-MULTI": calc, "N-SUB-MULTI": calc,
    "N-MUL-MULTI": calc, "N-DIV-MULTI": calc, "N-ORDER": calc, "N-POWER": calc,
    "EQ-ADD-SUB": eq, "EQ-MUL": eq, "F-MIXED": f_mixed, "F-REDUCE": f_reduce,
    "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol, "MOTION": motion,
    "N-DIVREM": divrem, "N-DIVTEST": divtest, "N-GCD": gcd_, "N-LCM": lcm_, "N-ROUND": round_, "P-PCT": pct,
    "U-LEN": lambda s: units(s, LEN), "U-MASS": lambda s: units(s, MASS), "U-TIME": lambda s: units(s, TIME),
    "WORD-1": word1, "WORD-2": word2,
}


def solve(skill: str, statement: str) -> Fraction | None:
    try:
        v = SOLVERS[skill](statement)
    except Exception:
        return None
    return None if v is None else Fraction(v)
