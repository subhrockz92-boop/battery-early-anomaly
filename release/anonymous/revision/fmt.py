"""Formatting + registry queries shared by make_tables, make_numbers and check_numbers.

A *ref* is a dict that names where a number comes from:
  {"csv": "R00_v2", "field": "value", "agg": None, "fmt": "auc", "q": {column: value, ...}}
  field: value | ci_low | ci_high | p_holm | p_raw | sig (+1 / -1 / 0 from a paired-difference row)
  agg:   None (exactly one row must match) | min | max | sum | median | absmax | count_sig (rows with field < 0.05)
  q:     column -> value, or column -> list of values (isin)
  fmt:   a key of FORMATS
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import load  # noqa: E402

MINUS = "$-$"


def _strip0(s):
    neg = s.startswith("-")
    s = s.lstrip("-")
    if s.startswith("0."):
        s = s[1:]
    return (MINUS if neg else "") + s


def f_auc(v):            # table style: .94, $-$.19, 1.00
    return "--" if not np.isfinite(v) else _strip0(f"{v:.2f}") if abs(round(v, 2)) < 1 else f"{v:.2f}"


def f_num2(v):           # text style: 0.94, $-$0.19
    s = f"{v:.2f}"
    return s.replace("-", MINUS)


def f_num3(v):           # 0.998
    return f"{v:.3f}".replace("-", MINUS)


def f_signed2(v):        # +0.59, $-$0.02
    s = f"{v:+.2f}"
    return s.replace("-", MINUS)


def f_p(v):              # 0.004, <0.001
    if not np.isfinite(v):
        return "--"
    return "$<$0.001" if v < 0.0005 else f"{v:.3f}"


def f_int(v):
    return f"{int(round(v)):,}".replace(",", "{,}")


def f_pct1(v):           # 95.9 (value already a fraction -> percent)
    return f"{100 * v:.1f}"


def f_pct0(v):           # 88 (value already in percent)
    return f"{v:.0f}"


def f_star(v):           # significance marker: v is p_holm
    return "*" if np.isfinite(v) and v < 0.05 else ""


def f_sig(v):           # field "sig": * = significantly below ours, dagger = significantly above ours
    return "*" if v > 0 else ("$^\\dagger$" if v < 0 else "")


def f_dagger(v):        # v = p_holm of the difference to the column's best method
    return "$^\\dagger$" if np.isfinite(v) and v >= 0.05 else ""


WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def f_word(v):           # 4 -> four (integers 0..20)
    return WORDS[int(round(v))]


def f_Word(v):           # 4 -> Four
    return f_word(v).capitalize()


FORMATS = {"word": f_word, "Word": f_Word, "auc": f_auc, "num2": f_num2, "num3": f_num3, "signed2": f_signed2, "p": f_p, "int": f_int,
           "pct1": f_pct1, "pct0": f_pct0, "star": f_star, "sig": f_sig, "dagger": f_dagger}


@lru_cache(maxsize=None)
def table(csv):
    return load(csv)


def value(ref):
    df = table(ref["csv"])
    m = np.ones(len(df), bool)
    for k, v in ref["q"].items():
        col = df[k].astype(str) if k == "N" else df[k]
        vals = [str(x) for x in v] if k == "N" and isinstance(v, (list, tuple)) else (str(v) if k == "N" else v)
        m &= (col.isin(vals) if isinstance(vals, (list, tuple)) else (col == vals)).to_numpy()
    rows = df[m]
    field = ref.get("field", "value")
    agg = ref.get("agg")
    if agg is None:
        if len(rows) != 1:
            raise KeyError(f"{len(rows)} rows match {ref}")
        if field == "sig":       # paired-difference row: +1 ours significantly better, -1 significantly worse, 0 n.s.
            r = rows.iloc[0]
            return float(0 if not (r["p_holm"] < 0.05) else np.sign(r["value"]))
        return float(rows[field].iloc[0])
    if len(rows) == 0:
        raise KeyError(f"no rows match {ref}")
    x = rows[field].astype(float)
    if agg in ("min", "max", "sum", "median"):
        return float(getattr(x, agg)())
    if agg == "absmax":
        return float(x.abs().max())
    if agg == "count_sig":
        return float((x < 0.05).sum())
    raise ValueError(agg)


def render(ref):
    return FORMATS[ref["fmt"]](value(ref))


def R(csv, fmt="auc", field="value", agg=None, **q):
    """Shorthand to build a ref."""
    return {"csv": csv, "field": field, "agg": agg, "fmt": fmt, "q": q}


def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
