"""One shared way to grade every model (Step 2, updated in Step 8 to remove the batch confound).

A model gives each cell a score: HIGHER score = "more likely to die early".
evaluate() compares those scores with the true cycle lives in data/processed/labels.csv.

Why Step 8 changed this: in the test set, 20 of 21 cells with cycle life < 550 come from batch 2,
so "short life < 550" is almost the same as "is batch 2". A model that only recognised the batch
would look excellent. The main metrics below are therefore computed so batch identity can't help.

Main metrics (batch-safe)
  rank_corr_within  Spearman correlation between score and SHORTNESS of life, computed inside each
                    batch separately and then averaged. +1 = perfect ordering, 0 = none.
  auc_rel           ROC-AUC for "in the bottom 25% of lifetimes WITHIN ITS OWN BATCH", computed only
                    over pairs of cells from the same batch (cells are never compared across batches),
                    with a 95% bootstrap CI.

Older metrics (kept for reference, confounded with batch on the test set)
  auc               ROC-AUC for "cycle_life < cutoff", with a 95% bootstrap CI
  pr_auc            average precision for the same task
  rank_corr         Spearman correlation pooled across batches

AUCs are NaN when a split has fewer than 3 cells in either class (the number would be meaningless).

Use in other scripts:
    from evaluate import evaluate, log_result
    res = evaluate(scores, split="test")   # scores: dict or Series, cell_id -> score
    log_result("isolation_forest", N=100, result=res)

Run directly to sanity-check the evaluator:
    python src/evaluate.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr

warnings.filterwarnings("ignore", category=ConstantInputWarning)   # constant scores -> NaN correlation
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "processed" / "labels.csv"
RESULTS = ROOT / "results" / "results.csv"

SPLITS = ["train", "test", "secondary_test"]
CUTOFFS = [550, 700]
REL_QUANTILE = 0.25     # "short life" = bottom 25% of lifetimes within the cell's own batch
MIN_PER_CLASS = 3
MIN_BATCH_CELLS = 5     # a batch needs at least this many cells in a split to get a within-batch correlation


def load_labels():
    df = pd.read_csv(LABELS)
    thr = df.groupby("batch")["cycle_life"].transform(lambda x: x.quantile(REL_QUANTILE))
    df["short_rel"] = (df["cycle_life"] <= thr).astype(int)
    return df


def _auc_within(y, score, batch):
    """AUC computed only over pairs of cells from the SAME batch: per-batch AUCs, weighted by
    each batch's number of (short, long) pairs. Cells are never compared across batches."""
    num = den = 0.0
    for b in np.unique(batch):
        m = batch == b
        p = int(y[m].sum())
        n = int(m.sum()) - p
        if p > 0 and n > 0:
            num += roc_auc_score(y[m], score[m]) * p * n
            den += p * n
    return num / den if den else np.nan


def _auc_within_ci(y, score, batch, n_boot, seed):
    """Within-batch AUC with a bootstrap 95% CI (cells resampled inside each batch)."""
    n_pos = int(y.sum())
    if min(n_pos, len(y) - n_pos) < MIN_PER_CLASS:
        return np.nan, np.nan, np.nan
    auc = _auc_within(y, score, batch)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(batch == b) for b in np.unique(batch)]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        a = _auc_within(y[idx], score[idx], batch[idx])
        if np.isfinite(a):
            boots.append(a)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return auc, lo, hi


def _auc_ci(y, score, n_boot, seed):
    """ROC-AUC with a bootstrap 95% CI; NaNs if a class has too few cells."""
    n_pos = int(y.sum())
    if min(n_pos, len(y) - n_pos) < MIN_PER_CLASS:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, score)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):          # skip resamples that contain only one class
            boots.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return auc, lo, hi


def evaluate(scores, split="test", cutoff=550, n_boot=300, seed=0, labels=None):
    """Grade one model's scores on one split. Returns a dict of metrics."""
    labels = load_labels() if labels is None else labels
    df = labels if split == "all" else labels[labels["split"] == split]
    s = pd.Series(scores, dtype=float)

    missing = set(df["cell_id"]) - set(s.index)
    if missing:
        raise ValueError(f"{len(missing)} cells in '{split}' have no score, e.g. {sorted(missing)[:3]}")

    score = s.loc[df["cell_id"]].to_numpy()
    life = df["cycle_life"].to_numpy()
    batch = df["batch"].to_numpy()

    within = [spearmanr(score[batch == b], -life[batch == b]).correlation
              for b in np.unique(batch) if (batch == b).sum() >= MIN_BATCH_CELLS]

    y_rel = df["short_rel"].to_numpy()
    y = (life < cutoff).astype(int)

    out = {"split": split, "cutoff": cutoff, "n_cells": len(y),
           "rank_corr_within": float(np.mean(within)) if within else np.nan,
           "n_short_rel": int(y_rel.sum()), "n_short": int(y.sum()),
           "rank_corr": spearmanr(score, -life).correlation}
    out["auc_rel"], out["auc_rel_lo"], out["auc_rel_hi"] = _auc_within_ci(y_rel, score, batch, n_boot, seed)
    out["auc"], out["auc_lo"], out["auc_hi"] = _auc_ci(y, score, n_boot, seed)
    out["pr_auc"] = average_precision_score(y, score) if np.isfinite(out["auc"]) else np.nan
    return out


def evaluate_all(scores, cutoffs=CUTOFFS, splits=SPLITS):
    """Evaluate on every split and cutoff. Returns a DataFrame."""
    labels = load_labels()
    return pd.DataFrame([evaluate(scores, sp, c, labels=labels) for sp in splits for c in cutoffs])


def log_result(model, N, result):
    """Append results (a dict or DataFrame from evaluate/evaluate_all) to results/results.csv."""
    df = pd.DataFrame([result]) if isinstance(result, dict) else result.copy()
    df.insert(0, "N", N)
    df.insert(0, "model", model)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)


def _show(title, table):
    cols = ["split", "rank_corr_within", "n_short_rel", "auc_rel", "auc_rel_lo", "auc_rel_hi"]
    print(f"\n=== {title} ===")
    print(table[table.cutoff == 550][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    labels = load_labels()
    ids = labels["cell_id"]

    print("Batch-relative label: bottom 25% of lifetimes within each batch")
    for b, g in labels.groupby("batch"):
        thr = g.loc[g.short_rel == 1, "cycle_life"].max()
        print(f"  batch {b}: short-life if cycle life <= {thr}  ({g.short_rel.sum()} of {len(g)} cells)")
    print("Short-life cells (batch-relative) per split:",
          labels.groupby("split")["short_rel"].sum().to_dict())

    rng = np.random.default_rng(1)
    random_scores = pd.Series(rng.normal(size=len(ids)), index=ids)
    perfect_scores = pd.Series(-labels["cycle_life"].to_numpy(), index=ids)
    batch_only = pd.Series(labels["batch"].to_numpy() == 2, index=ids).astype(float)

    _show("Random scores (expect near 0.5 AUC, near 0 correlation)", evaluate_all(random_scores))
    _show("Perfect scores (expect 1.0)", evaluate_all(perfect_scores))
    _show("Batch-only cheat score: 'is batch 2' (expect near 0.5 AUC, NaN or ~0 correlation)",
          evaluate_all(batch_only))