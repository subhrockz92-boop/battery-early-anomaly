"""Shared statistics for every revision experiment (ground rule 6). Implemented once, used everywhere.

Reused from the existing code (unchanged definitions):
  auc_within   batch-safe AUC, Eq. 2 (per-batch AUCs weighted by n+_b * n-_b)   <- src/compare.py
  fast_auc     ROC-AUC via the Mann-Whitney rank formula (ties count 1/2)       <- src/compare.py
  holm         Holm step-down adjusted p-values                                <- src/compare.py

New here:
  labels(q)          batch-safe label for any quantile q (Eq. 1); split 'secondary_test' renamed 'validation'
  rho_within         within-batch Spearman rho with -life, averaged over batches (Eq. 3)
  joint_bootstrap    resamples cells WITHIN each batch; every method is recomputed on the SAME resample.
                     Returns each method's 95% percentile interval (first N_BOOT = 2,000 resamples) and,
                     against a reference method, the paired difference's interval and two-sided bootstrap
                     p = min(1, 2 * min(P(d* <= 0), P(d* >= 0)))  (same formula as src/compare.py)
                     from N_BOOT_PAIRED = 20,000 resamples (authors' decision D10, 2026-12-19: 2,000
                     resamples made borderline Holm decisions depend on the seed).
  auc_within_matrix  batch-safe AUC of many scores at once (identical to auc_within, vectorised).
All scores must be oriented so that higher = "more likely to die early".
SEED = 2027 for every random step introduced by the revision.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compare import auc_within, fast_auc, holm  # noqa: E402  (reuse, rule 6)

SEED = 2027
N_BOOT = 2000            # confidence intervals
N_BOOT_PAIRED = 20000    # paired tests (D10)
MIN_BATCH_CELLS = 5            # as src/evaluate.py: a batch needs >= 5 cells for a within-batch rho
SPLIT_NAMES = {"train": "train", "test": "test", "secondary_test": "validation"}

__all__ = ["SEED", "N_BOOT", "N_BOOT_PAIRED", "auc_within", "auc_within_matrix", "fast_auc", "holm", "labels", "rho_within", "auc_pooled",
           "joint_bootstrap", "ci", "paired_p"]


def labels(q=0.25):
    """labels.csv with the batch-safe label y = 1[L <= q-quantile of L in the cell's batch] (Eq. 1).
    Column 'split' uses the revision names: train / test / validation."""
    df = pd.read_csv(ROOT / "data" / "processed" / "labels.csv")
    thr = df.groupby("batch")["cycle_life"].transform(lambda x: x.quantile(q))
    df["short_rel"] = (df["cycle_life"] <= thr).astype(int)
    df["split"] = df["split"].map(SPLIT_NAMES)
    return df


def rho_within(score, life, batch, min_cells=MIN_BATCH_CELLS):
    """Eq. 3: mean over batches of Spearman(score, -life) inside each batch."""
    r = [spearmanr(score[batch == b], -life[batch == b]).correlation
         for b in np.unique(batch) if (batch == b).sum() >= min_cells]
    r = [x for x in r if np.isfinite(x)]
    return float(np.mean(r)) if r else np.nan


def auc_pooled(y, s, batch=None):
    """Ordinary ROC-AUC over all cells (no batch-safe weighting). `batch` is ignored (signature match)."""
    return fast_auc(np.asarray(y), np.asarray(s))


def ci(boots):
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    return (np.nan, np.nan) if len(b) == 0 else tuple(np.percentile(b, [2.5, 97.5]))


def paired_p(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def auc_within_matrix(y, S, batch):
    """Batch-safe AUC (Eq. 2) for every column of S (n cells x M scores). Same as auc_within, vectorised."""
    S = np.asarray(S, float)
    num, den = np.zeros(S.shape[1]), 0.0
    for b in np.unique(batch):
        m = batch == b
        yb = y[m]
        p = int(yb.sum())
        n = len(yb) - p
        if p == 0 or n == 0:
            continue
        r = rankdata(S[m], axis=0)
        num += (r[yb == 1].sum(axis=0) - p * (p + 1) / 2)
        den += p * n
    return num / den if den else np.full(S.shape[1], np.nan)


def pooled_matrix(y, S, batch=None):
    return auc_within_matrix(y, S, np.zeros(len(y)))


def joint_bootstrap(scores, y, batch, ref=None, metric=auc_within, n_boot=N_BOOT, n_boot_paired=N_BOOT_PAIRED,
                    seed=SEED):
    """scores: dict name -> score array (same cells, same order as y and batch).

    Returns a DataFrame, one row per method, with columns
      method, value, ci_low, ci_high          the metric and its 95% interval (first n_boot resamples)
      delta, delta_low, delta_high, p         only if ref is given: value(ref) - value(method), paired over the
                                              same resamples (n_boot_paired of them); NaN for ref itself
    Cells are resampled with replacement inside each batch; all methods share each resample.
    metric: auc_within (batch-safe AUC, vectorised), auc_pooled (ordinary AUC), or any f(y, s, batch).
    """
    names = list(scores)
    S = np.column_stack([np.asarray(scores[m], float) for m in names])
    y, batch = np.asarray(y), np.asarray(batch)
    fast = {auc_within: auc_within_matrix, auc_pooled: pooled_matrix}.get(metric)
    f = fast or (lambda yy, SS, bb: np.array([metric(yy, SS[:, j], bb) for j in range(SS.shape[1])]))
    point = f(y, S, batch)
    total = max(n_boot, n_boot_paired if ref is not None else 0)
    groups = [np.flatnonzero(batch == b) for b in np.unique(batch)]
    rng = np.random.default_rng(seed)
    boots = np.full((total, len(names)), np.nan)
    for i in range(total):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        boots[i] = f(y[idx], S[idx], batch[idx])
    rows = []
    r = names.index(ref) if ref is not None else None
    for j, m in enumerate(names):
        lo, hi = ci(boots[:n_boot, j])
        row = {"method": m, "value": point[j], "ci_low": lo, "ci_high": hi}
        if r is not None and j != r:
            d = boots[:, r] - boots[:, j]
            dlo, dhi = ci(d)
            row.update(delta=point[r] - point[j], delta_low=dlo, delta_high=dhi, p=paired_p(d))
        rows.append(row)
    return pd.DataFrame(rows)
