"""Results registry (Phase 1.1): every experiment writes ONE tidy CSV to results/revision/.

Required columns (in this order):
  experiment  e.g. 'R00_v2', 'E1_confound'
  method      code name (paper name via revision/names.py)
  input       what the method sees: 'dQ curve', '15 features', 'capacity series', ...
  dataset     'severson' | 'hust'
  split       'train' | 'test' | 'validation' | 'hust'
  N           cycles used (integer; NaN if not applicable)
  metric      e.g. 'auc_batchsafe', 'auc_pooled_550', 'rho_within', 'delta_auc', 'count'
  value
  ci_low, ci_high   95% bootstrap interval (NaN if not applicable)
  p_holm      Holm-adjusted p-value (NaN if not a test)
  notes       free text: settings, 'pre-registered (commit 71d49c2)', 'exploratory (not pre-registered)', ...
Optional extra columns, always after the required ones:
  p_raw       unadjusted p-value
  family      the set of comparisons a Holm correction was applied over
  versus      for paired differences: the reference method (value = metric(versus) - metric(method))
  key         an extra qualifier (alarm target, label quantile, curve, PC index, ...)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "results" / "revision"
COLUMNS = ["experiment", "method", "input", "dataset", "split", "N", "metric", "value",
           "ci_low", "ci_high", "p_holm", "notes"]
EXTRA = ["p_raw", "family", "versus", "key"]


class Registry:
    def __init__(self, experiment):
        self.experiment = experiment
        self.rows = []

    def add(self, method, metric, value, *, input="", dataset="severson", split="", N=np.nan,
            ci_low=np.nan, ci_high=np.nan, p_holm=np.nan, notes="", p_raw=np.nan, family="",
            versus="", key=""):
        self.rows.append(dict(experiment=self.experiment, method=method, input=input, dataset=dataset,
                              split=split, N=N, metric=metric, value=value, ci_low=ci_low,
                              ci_high=ci_high, p_holm=p_holm, notes=notes, p_raw=p_raw, family=family,
                              versus=versus, key=str(key)))

    def frame(self):
        df = pd.DataFrame(self.rows, columns=COLUMNS + EXTRA)
        df["N"] = pd.array(df["N"], dtype="Int64")
        return df

    def save(self, name=None):
        df = self.frame()
        dup = df.duplicated(["method", "input", "dataset", "split", "N", "metric", "versus", "key", "family"])
        if dup.any():
            raise ValueError(f"duplicate registry rows:\n{df[dup].head()}")
        OUTDIR.mkdir(parents=True, exist_ok=True)
        path = OUTDIR / f"{name or self.experiment}.csv"
        df.to_csv(path, index=False)
        print(f"Saved {path} ({len(df)} rows)")
        return path


def load(*names):
    """Concatenate registry CSVs by name (without .csv). Missing files raise."""
    frames = []
    for n in names:
        df = pd.read_csv(OUTDIR / f"{n}.csv", keep_default_na=True)
        df["N"] = pd.array(df["N"], dtype="Int64")
        for c in ["key", "family", "versus", "input", "notes", "split"]:
            df[c] = df[c].fillna("").astype(str)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def get(df, **q):
    """Exactly one row matching every column=value in q (raises otherwise)."""
    m = np.ones(len(df), bool)
    for k, v in q.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise KeyError(f"{m.sum()} rows match {q}")
    return df[m].iloc[0]
