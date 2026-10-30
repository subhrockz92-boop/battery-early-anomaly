"""Step 10: use EVERY cycle from 11 to N instead of just cycle N.

dq_logvar compares exactly two cycles (N and 10), so at small N it is mostly measurement noise.
Here, for each cell, we compute log10 var(Q_k - Q_10) at every cycle k = 11..N (the lines in
results/curves_overview.png) and turn that trajectory into a score in four ways:

  dq_logvar_point    value at cycle N only (the current method, recomputed here for comparison)
  dq_logvar_mean10   average over the last 10 cycles (simple noise reduction)
  dq_logvar_smooth   robust (Theil-Sen) trend line through cycles 11..N, read off at cycle N
  dq_logvar_growth   slope of that trend line: how fast the cell's curve is changing

All are unsupervised and self-referenced (each cell is compared only with its own cycle 10).
Labels are used only inside evaluate().

Run from the project root (after make_curves.py and run_baselines.py):
    python src/trajectory.py
Outputs:
    rows added to results/results.csv (rerunning replaces them, it doesn't duplicate)
    results/trajectory.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import theilslopes

from evaluate import RESULTS, evaluate_all, load_labels, log_result

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
FIGURE = ROOT / "results" / "trajectory.png"
NS = [20, 30, 40, 50, 60, 80, 100]
REF = 10
WINDOW = 10
NEW = ["dq_logvar_point", "dq_logvar_mean10", "dq_logvar_smooth", "dq_logvar_growth"]


def logvar_per_cycle(Q):
    """log10 var(Q_k - Q_REF) for every cell and cycle; column k-1 holds cycle k."""
    dQ = Q - Q[:, REF - 1:REF, :]
    return np.log10(dQ.var(axis=2) + 1e-12)


def scores_at(lv, N):
    ks = np.arange(REF + 1, N + 1)
    seg = lv[:, REF:N]                       # cycles 11..N
    smooth, growth = [], []
    for row in seg:
        slope, intercept, _, _ = theilslopes(row, ks)
        smooth.append(intercept + slope * N)
        growth.append(slope)
    return {
        "dq_logvar_point": seg[:, -1],
        "dq_logvar_mean10": seg[:, -WINDOW:].mean(axis=1),
        "dq_logvar_smooth": np.array(smooth),
        "dq_logvar_growth": np.array(growth),
    }


def main():
    data = np.load(CURVES, allow_pickle=True)
    ids = data["cell_ids"]
    lv = logvar_per_cycle(data["Q"].astype(float))

    if RESULTS.exists():                    # drop rows from an earlier run of this script
        r = pd.read_csv(RESULTS)
        r[~r.model.isin(NEW)].to_csv(RESULTS, index=False)

    for N in NS:
        for name, s in scores_at(lv, N).items():
            log_result(name, N, evaluate_all(pd.Series(s, index=ids)))
        print(f"N = {N:3d}: done")

    r = pd.read_csv(RESULTS)
    show = ["dq_logvar"] + NEW

    def table(split, metric):
        t = r[(r.split == split) & (r.cutoff == 550) & r.model.isin(show)]
        return t.pivot(index="model", columns="N", values=metric).reindex(index=show, columns=NS).round(2)

    print("\n(dq_logvar = the Step 4 baseline from features.py; it has no N = 30 or 50)")
    print("\n1. Test set: within-batch rank correlation:")
    print(table("test", "rank_corr_within").to_string())
    print("\n2. Batch 3: within-batch rank correlation:")
    print(table("secondary_test", "rank_corr_within").to_string())
    print("\n3. Test set: AUC, bottom 25% of own batch:")
    print(table("test", "auc_rel").to_string())
    print("\n4. Batch 3: AUC, bottom 25% of own batch:")
    print(table("secondary_test", "auc_rel").to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in show:
        style = dict(color="black", ls="--") if name == "dq_logvar" else {}
        for ax, split in zip(axes, ["test", "secondary_test"]):
            t = r[(r.model == name) & (r.split == split) & (r.cutoff == 550) & r.N.isin(NS)].sort_values("N")
            ax.plot(t.N, t.auc_rel, marker="o", label=name, **style)
            ax.fill_between(t.N, t.auc_rel_lo, t.auc_rel_hi, alpha=0.06, color=style.get("color"))
    for ax, title in zip(axes, ["Test set (batches 1 + 2)", "Secondary test (batch 3)"]):
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.axhline(0.8, color="grey", lw=0.8, ls="--")
        ax.set(title=f"{title}: AUC, bottom 25% of own batch", xlabel="Cycles used (N)",
               ylabel="ROC-AUC", ylim=(0.0, 1.02))
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {FIGURE}")


if __name__ == "__main__":
    main()