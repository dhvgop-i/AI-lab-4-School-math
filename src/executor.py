"""Safe executor for the Python code the model writes (tool use / program-of-thought).

The model decides *what* to compute; this module only evaluates its code with exact arithmetic.
Allowed: number literals, + - * / // % ** (bounded), unary -, simple assignments, and a few
calculator functions (gcd, lcm, Fraction, round, abs, min, max, int, floor, ceil, sqrt of exact squares).
No imports (``import math`` lines are ignored), no attributes except math.<fn>, no other names.
Code it cannot handle (loops, ifs, helper functions, subscripts) falls back to real Python in an
isolated, rlimited subprocess (src/sandbox_runner.py) with the same exact-fraction semantics.
Decimal literals are parsed exactly (8.586 -> Fraction(8586, 1000)), so 8.586*1000 == 8586.
``round`` follows school rounding (half away from zero), not Python's banker's rounding.
"""
from __future__ import annotations

import ast
import math
import re
import json
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path

MAX_ABS = 10**40
MAX_EXP = 64
MAX_ITEMS = 10_000
_CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def _to_int(x: Fraction) -> int:
    if x.denominator != 1:
        raise ValueError("integer expected")
    return int(x)


def _round(x: Fraction, nd: Fraction | int = 0) -> Fraction:
    q = Fraction(10) ** (-int(nd))
    y = abs(x) / q
    r = math.floor(y + Fraction(1, 2)) * q
    return r if x >= 0 else -r


def _root(x: Fraction, k: int) -> Fraction:
    for part in (x.numerator, x.denominator):
        r = round(abs(part) ** (1 / k))
        if r**k != abs(part):
            raise ValueError("inexact root")
    return Fraction(round(x.numerator ** (1 / k)) if x >= 0 else 0, round(x.denominator ** (1 / k)))


def _sqrt(x: Fraction) -> Fraction:
    n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
    if n * n != x.numerator or d * d != x.denominator:
        raise ValueError("sqrt of a non-square")
    return Fraction(n, d)


def _range(*a):
    ints = [_to_int(x) for x in a]
    r = range(*ints)
    if len(r) > MAX_ITEMS:
        raise ValueError("range too long")
    return [Fraction(i) for i in r]


FUNCS = {
    "gcd": lambda *a: Fraction(math.gcd(*map(_to_int, a))),
    "lcm": lambda *a: Fraction(math.lcm(*map(_to_int, a))),
    "Fraction": lambda a, b=Fraction(1): Fraction(a) / Fraction(b),
    "round": _round,
    "abs": abs,
    "min": min,
    "max": max,
    "int": lambda a: Fraction(math.trunc(a)),
    "floor": lambda a: Fraction(math.floor(a)),
    "ceil": lambda a: Fraction(math.ceil(a)),
    "sqrt": _sqrt,
    "isqrt": lambda a: Fraction(math.isqrt(_to_int(a))),
    "sum": lambda *a: sum(a[0] if len(a) == 1 and isinstance(a[0], list) else a, Fraction(0)),
    "print": lambda *a: a[-1] if a else None,
    "len": lambda a: Fraction(len(a)),
    "range": lambda *a: _range(*a),
}


class _Eval:
    def __init__(self):
        self.env: dict[str, object] = {}

    def check(self, v):
        if isinstance(v, Fraction) and (abs(v.numerator) > MAX_ABS or v.denominator > MAX_ABS):
            raise ValueError("number too large")
        return v

    def ev(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("unsupported constant")
            return Fraction(repr(node.value)) if isinstance(node.value, float) else Fraction(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            raise NameError(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = self.ev(node.left), self.ev(node.right)
            op = node.op
            if isinstance(op, ast.Add):
                r = a + b
            elif isinstance(op, ast.Sub):
                r = a - b
            elif isinstance(op, ast.Mult):
                r = a * b
            elif isinstance(op, ast.Div):
                r = a / b
            elif isinstance(op, ast.FloorDiv):
                r = Fraction(a // b)
            elif isinstance(op, ast.Mod):
                r = a % b
            elif isinstance(op, ast.Pow):
                if b.denominator in (2, 3) and b.numerator == 1:      # x ** (1/2), x ** (1/3): exact roots only
                    return _root(a, b.denominator)
                e = _to_int(b)
                if abs(e) > MAX_EXP:
                    raise ValueError("exponent too large")
                r = a**e
            else:
                raise ValueError("unsupported operator")
            return self.check(Fraction(r))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return [self.ev(e) for e in node.elts]
        if isinstance(node, ast.Compare):
            left = self.ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = self.ev(comp)
                if not _CMP[type(op)](left, right):
                    return Fraction(0)
                left = right
            return Fraction(1)
        if isinstance(node, ast.BoolOp):
            vals = [self.ev(v) for v in node.values]
            return Fraction(int(all(vals) if isinstance(node.op, ast.And) else any(vals)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return Fraction(int(not self.ev(node.operand)))
        if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
            if len(node.generators) != 1 or not isinstance(node.generators[0].target, ast.Name):
                raise ValueError("only simple comprehensions")
            gen = node.generators[0]
            items = self.ev(gen.iter)
            if not isinstance(items, list) or len(items) > MAX_ITEMS:
                raise ValueError("bad iterable")
            saved, out = dict(self.env), []
            for it in items:
                self.env[gen.target.id] = it
                if all(self.ev(c) for c in gen.ifs):
                    out.append(self.ev(node.elt))
            self.env = saved
            return out
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                              and f.value.id in ("math", "fractions")) else getattr(f, "id", None)
            if name not in FUNCS or node.keywords:
                raise ValueError(f"function not allowed: {name}")
            args = [self.ev(a) for a in node.args]
            return self.check(FUNCS[name](*args))
        raise ValueError(f"unsupported syntax: {type(node).__name__}")

    def run(self, code: str):
        code = textwrap.dedent(code)
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError:
            # drop prose lines the model left inside the block (e.g. "Відповідь: 4") and retry
            kept = [ln for ln in code.splitlines() if not re.match(r"\s*[А-ЯЄІЇҐа-яєіїґ]", ln)]
            tree = ast.parse("\n".join(kept), mode="exec")
        last = None
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
                continue  # prose such as "Відповідь: 4" parses as a bare annotation in Python 3
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                last = self.env[stmt.targets[0].id] = self.ev(stmt.value)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                last = self.env[stmt.target.id] = self.ev(
                    ast.BinOp(left=ast.Name(id=stmt.target.id), op=stmt.op, right=stmt.value))
            elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                  and getattr(stmt.value.func, "id", None) == "print"):
                # print(...) only displays a value (often an f-string); use it if it evaluates, else skip
                try:
                    v = self.ev(stmt.value)
                    last = v if v is not None else last
                except Exception:
                    pass
            elif isinstance(stmt, ast.Expr):
                v = self.ev(stmt.value)
                if v is not None:
                    last = v
            else:
                raise ValueError(f"statement not allowed: {type(stmt).__name__}")
        for key in ("answer", "result", "відповідь"):
            if key in self.env:
                return self.env[key]
        return last


def extract_code(text: str) -> str | None:
    blocks = _CODE_RE.findall(text or "")
    return blocks[-1].strip() if blocks else None


_RUNNER = Path(__file__).with_name("sandbox_runner.py")
SANDBOX = True  # set False to use only the exact whitelist evaluator (ablation)


def run_sandboxed(code: str, timeout: float = 5.0) -> Fraction | None:
    """Fallback: run the code with real Python in an isolated, rlimited subprocess (see sandbox_runner)."""
    try:
        p = subprocess.run([sys.executable, "-I", str(_RUNNER)], input=code, capture_output=True,
                           text=True, timeout=timeout)
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    return Fraction(out["value"]) if out.get("value") else None


def run_code(code: str, sandbox: bool | None = None) -> Fraction | None:
    """Evaluate model code; returns an exact value or None on any error.
    Fast path: the exact in-process AST evaluator. If it cannot handle the code (loops, ifs, defs, ...),
    fall back to the sandboxed subprocess."""
    try:
        v = _Eval().run(code)
        if v is not None and not isinstance(v, list):
            return Fraction(v)
    except Exception:
        pass
    return run_sandboxed(code) if (SANDBOX if sandbox is None else sandbox) else None


def code_answer(text: str) -> Fraction | None:
    code = extract_code(text)
    return run_code(code) if code else None
