"""Step 2: one shared way to grade every model.

A model gives each cell a score: HIGHER score = "more likely to die early".
evaluate() compares those scores with the true cycle lives in data/processed/labels.csv.

Metrics
  auc        ROC-AUC for "cycle_life < cutoff" (0.5 = random, 1.0 = perfect), with a 95% bootstrap CI.
             Set to NaN when the split has fewer than 3 cells in either class (e.g. secondary_test
             at cutoff 550 has only 1 short-life cell), because the number would be meaningless.
  pr_auc     average precision for the same task (useful when one class is rare).
  rank_corr  Spearman correlation between score and SHORTNESS of life (-cycle_life):
             +1 = scores order the cells perfectly by lifetime, 0 = no relation.
             Needs no cutoff, so it works on every split.

Use in other scripts:
    from evaluate import evaluate, log_result
    res = evaluate(scores, split="test", cutoff=550)   # scores: dict or Series, cell_id -> score
    log_result("isolation_forest", N=100, result=res)

Run directly to sanity-check the evaluator:
    python src/evaluate.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "processed" / "labels.csv"
RESULTS = ROOT / "results" / "results.csv"

SPLITS = ["train", "test", "secondary_test"]
CUTOFFS = [400, 550, 700]   # report several, so conclusions don't hinge on one number
MIN_PER_CLASS = 3


def load_labels():
    return pd.read_csv(LABELS)


def evaluate(scores, split="test", cutoff=550, n_boot=1000, seed=0, labels=None):
    """Grade one model's scores on one split. Returns a dict of metrics."""
    labels = load_labels() if labels is None else labels
    df = labels if split == "all" else labels[labels["split"] == split]
    s = pd.Series(scores, dtype=float)

    missing = set(df["cell_id"]) - set(s.index)
    if missing:
        raise ValueError(f"{len(missing)} cells in '{split}' have no score, e.g. {sorted(missing)[:3]}")

    score = s.loc[df["cell_id"]].to_numpy()
    life = df["cycle_life"].to_numpy()
    y = (life < cutoff).astype(int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())

    out = {"split": split, "cutoff": cutoff, "n_cells": len(y), "n_short": n_pos,
           "auc": np.nan, "auc_lo": np.nan, "auc_hi": np.nan, "pr_auc": np.nan,
           "rank_corr": spearmanr(score, -life).correlation}

    if min(n_pos, n_neg) < MIN_PER_CLASS:
        return out   # too few cells in one class for AUC to mean anything

    out["auc"] = roc_auc_score(y, score)
    out["pr_auc"] = average_precision_score(y, score)

    # bootstrap: resample cells with replacement, recompute AUC, take the 2.5th/97.5th percentiles
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):          # skip resamples that contain only one class
            boots.append(roc_auc_score(y[idx], score[idx]))
    out["auc_lo"], out["auc_hi"] = np.percentile(boots, [2.5, 97.5])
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
    cols = ["split", "cutoff", "n_short", "auc", "auc_lo", "auc_hi", "rank_corr"]
    print(f"\n=== {title} ===")
    print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    labels = load_labels()
    ids = labels["cell_id"]

    print("Class balance at each cutoff (short-life cells / total):")
    for c in CUTOFFS:
        counts = {sp: f"{(g.cycle_life < c).sum()}/{len(g)}" for sp, g in labels.groupby("split")}
        print(f"  cutoff {c}: {counts}")

    rng = np.random.default_rng(1)
    random_scores = pd.Series(rng.normal(size=len(ids)), index=ids)
    perfect_scores = pd.Series(-labels["cycle_life"].to_numpy(), index=ids)

    _show("Random scores (expect AUC near 0.5, rank_corr near 0)", evaluate_all(random_scores))
    _show("Perfect scores (expect AUC = 1.0, rank_corr = 1.0)", evaluate_all(perfect_scores))
    print("\nNaN AUC = too few cells in one class at that cutoff; use rank_corr there instead.")