"""Step 3: turn each cell's first N cycles into features the models can use.

For every cell and every N in NS it computes:
  1. Hand-crafted features (following Severson et al. 2019), saved to data/processed/features.csv
     (one row per cell per N):
       dq_*        statistics of the delta-Q(V) curve = Q_N(V) - Q_ref(V), i.e. how the discharge
                   curve changed between an early reference cycle and cycle N
                   (ref = cycle 10, or cycle 2 when N = 10)
       qd_*        discharge capacity: slope/intercept of the fade over cycles 2..N, value at cycle 2,
                   max minus cycle 2
       ir_*        internal resistance: cycle 2, minimum, change from cycle 2 to N
       chargetime_first5, tavg_mean, tmax_max
  2. The raw delta-Q(V) curves (1000 voltage points each), saved to data/processed/dq_curves.npz,
     for the deep models later.

It only ever uses cycles 1..N, so nothing from the future leaks in.
No labels are used here; at the end it prints a quick preview check using evaluate().

Run from the project root:
    python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from evaluate import SPLITS, evaluate, load_labels
from prepare_data import load_clean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
NS = [10, 20, 40, 60, 80, 100]


def qdlin(cell, cycle):
    """Discharge capacity vs voltage (1000 points) for a 1-based cycle number."""
    return np.asarray(cell["cycles"][str(cycle - 1)]["Qdlin"], dtype=float).ravel()


def summary(cell, key, last_cycle):
    """Per-cycle summary values for cycles 2..last_cycle (cycle 1 is skipped, as in the paper)."""
    return np.asarray(cell["summary"][key], dtype=float).ravel()[1:last_cycle]


def log_abs(x):
    return float(np.log10(np.abs(x) + 1e-12))


def cell_features(cell, N):
    ref = 2 if N <= 10 else 10
    dq = qdlin(cell, N) - qdlin(cell, ref)

    qd = summary(cell, "QD", N)
    ir = summary(cell, "IR", N)
    cyc = np.arange(2, N + 1)
    ok = np.isfinite(qd)
    slope, intercept = np.polyfit(cyc[ok], qd[ok], 1)

    feats = {
        "dq_logvar": log_abs(np.var(dq)),
        "dq_logmin": log_abs(np.min(dq)),
        "dq_mean": float(np.mean(dq)),
        "dq_skew": float(skew(dq)),
        "dq_kurt": float(kurtosis(dq)),
        "qd_slope": slope,
        "qd_intercept": intercept,
        "qd_cycle2": qd[0],
        "qd_max_minus_c2": np.nanmax(qd) - qd[0],
        "ir_cycle2": ir[0],
        "ir_min": np.nanmin(ir),
        "ir_change": ir[-1] - ir[0],
        "chargetime_first5": np.nanmean(summary(cell, "chargetime", 6)),
        "tavg_mean": np.nanmean(summary(cell, "Tavg", N)),
        "tmax_max": np.nanmax(summary(cell, "Tmax", N)),
    }
    return feats, dq


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    cells = load_clean()

    rows, curves = [], {}
    for N in NS:
        dqs = []
        for cid in labels["cell_id"]:
            f, dq = cell_features(cells[cid], N)
            rows.append({"cell_id": cid, "N": N, **f})
            dqs.append(dq)
        curves[f"N{N}"] = np.vstack(dqs)
        print(f"N = {N:3d}: done")

    feats = pd.DataFrame(rows)
    feats.to_csv(OUT / "features.csv", index=False)
    np.savez_compressed(OUT / "dq_curves.npz", cell_ids=labels["cell_id"].to_numpy(), **curves)
    print(f"\nSaved {OUT / 'features.csv'}  ({len(feats)} rows, {feats.shape[1] - 2} features)")
    print(f"Saved {OUT / 'dq_curves.npz'}  (one {curves['N100'].shape} array per N)")

    bad = feats.drop(columns=["cell_id", "N"])
    bad = bad.columns[~np.isfinite(bad).all()].tolist()
    print("\nFeatures with NaN/inf values:", bad if bad else "none")

    # Preview check: Severson's single strongest feature, used directly as an anomaly score
    # (higher variance of delta-Q = expected to die earlier). Not a model yet, just a sanity check.
    print("\nPreview: dq_logvar used directly as the score")
    preview = []
    for N in NS:
        s = feats[feats["N"] == N].set_index("cell_id")["dq_logvar"]
        row = {"N": N}
        for sp in SPLITS:
            row[f"rank_corr_{sp}"] = evaluate(s, sp, 550, n_boot=50, labels=labels)["rank_corr"]
        r = evaluate(s, "test", 550, n_boot=500, labels=labels)
        row["auc_test_550"] = r["auc"]
        row["ci"] = f"[{r['auc_lo']:.2f}, {r['auc_hi']:.2f}]"
        preview.append(row)
    print(pd.DataFrame(preview).round(3).to_string(index=False))


if __name__ == "__main__":
    main()