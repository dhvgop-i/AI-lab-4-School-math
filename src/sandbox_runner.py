"""Sandboxed fallback for model-written Python that the exact AST evaluator cannot handle
(loops, ifs, helper functions, subscripts, ...). Run as a separate process:

    python -I src/sandbox_runner.py < code.py      ->  prints {"value": "p/q"} or {"error": "..."}

Restrictions: CPU and memory rlimits, no names or attributes starting with "_", imports only from a
whitelist, a curated set of builtins (no open/eval/exec/getattr/type/...). Float literals become exact
Fractions, "/" between ints/Fractions is exact (Fraction) division instead of float division, and round()
uses school rounding (half away from zero), same as src/executor.py.
"""
import ast
import json
import math
import sys
import textwrap
from fractions import Fraction

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:  # non-Linux: rely on the parent's timeout
    pass

SAFE_MODULES = {"math", "fractions", "decimal", "statistics", "itertools", "functools"}
FORBIDDEN_NODES = (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Yield,
                   ast.YieldFrom, ast.With, ast.AsyncWith, ast.AsyncFor, ast.Try, ast.Raise, ast.Delete)


def school_round(x, nd=None):
    q = Fraction(x)
    step = Fraction(10) ** (-int(nd or 0))
    r = math.floor(abs(q) / step + Fraction(1, 2)) * step
    r = r if q >= 0 else -r
    return int(r) if nd is None else r


def to_fraction(x=0):
    if isinstance(x, str):
        return Fraction(x.strip().replace(",", "."))
    if isinstance(x, float):
        return Fraction(repr(x))
    return Fraction(x)


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in SAFE_MODULES:
        raise ImportError(f"import of {name} not allowed")
    return __import__(name, globals, locals, fromlist, level)


def exact_div(a, b):
    """a / b without float rounding when both sides are exact numbers (as in the fast-path evaluator)."""
    if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)) and not isinstance(a, bool) and not isinstance(b, bool):
        return Fraction(a) / Fraction(b)
    return a / b


PRINTED = []


def _print(*args, **kw):
    PRINTED.append(args)


SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range, "int": int,
    "float": to_fraction, "round": school_round, "str": str, "list": list, "dict": dict, "tuple": tuple,
    "set": set, "sorted": sorted, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
    "any": any, "all": all, "divmod": divmod, "pow": pow, "print": _print, "isinstance": isinstance,
    "reversed": reversed, "bool": bool, "Fraction": Fraction, "True": True, "False": False, "None": None,
    "__import__": _import, "hw4_exact_div": exact_div, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
}


class _Check(ast.NodeTransformer):
    def generic_visit(self, node):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"{type(node).__name__} not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private name")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private attribute")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m.split(".")[0] not in SAFE_MODULES for m in mods):
                raise ValueError("import not allowed")
        return super().generic_visit(node)

    def visit_BinOp(self, node):  # a / b -> hw4_exact_div(a, b)
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            return ast.Call(func=ast.Name(id="hw4_exact_div", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        return node

    def visit_AugAssign(self, node):  # x /= b -> x = hw4_exact_div(x, b)
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Div) and isinstance(node.target, ast.Name):
            load = ast.Name(id=node.target.id, ctx=ast.Load())
            return ast.Assign(targets=[node.target], value=ast.Call(
                func=ast.Name(id="hw4_exact_div", ctx=ast.Load()), args=[load, node.value], keywords=[]))
        return node

    def visit_Constant(self, node):  # 8.586 -> Fraction('8.586'), exact decimal arithmetic
        if isinstance(node.value, float):
            return ast.Call(func=ast.Name(id="Fraction", ctx=ast.Load()),
                            args=[ast.Constant(repr(node.value))], keywords=[])
        return node


def as_number(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    if isinstance(v, float) and math.isfinite(v):
        return Fraction(f"{v:.10g}")
    try:
        return Fraction(v)  # Decimal and friends
    except Exception:
        return None


def main():
    code = textwrap.dedent(sys.stdin.read())
    tree = ast.fix_missing_locations(_Check().visit(ast.parse(code, mode="exec")))
    env = {"__builtins__": SAFE_BUILTINS}
    exec(compile(tree, "<model>", "exec"), env)
    for key in ("answer", "result", "відповідь"):
        if key in env and as_number(env[key]) is not None:
            return as_number(env[key])
    for args in reversed(PRINTED):
        for a in reversed(args):
            if as_number(a) is not None:
                return as_number(a)
    return None


if __name__ == "__main__":
    try:
        v = main()
        out = {"value": None if v is None else f"{v.numerator}/{v.denominator}"}
    except BaseException as e:  # noqa: BLE001 - any failure is just "no value"
        out = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    sys.stdout = sys.__stdout__
    print(json.dumps(out))
