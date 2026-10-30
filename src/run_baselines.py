"""Step 4: run the baseline models for every N and grade them all the same way.

Every model gives each cell a score (HIGHER = more likely to die early).

Unsupervised (never see labels):
  capacity_slope     how fast capacity is fading over cycles 2..N (score = -slope)
  dq_logvar          Severson's strongest single feature, used directly as the score
  isolation_forest   flags cells that are unusual across all 15 features
  lof                Local Outlier Factor: unusual compared with nearby cells
  mahalanobis        distance from the "average" training cell

Supervised reference (USES labels, so it is NOT our method; it shows the ceiling):
  logreg_SUPERVISED  logistic regression trained on the train cells' short-life labels

Step 6 adds "_dq" versions of isolation_forest, lof, mahalanobis and logreg that use only the five
delta-Q(V) degradation features (start-of-life features like IR at cycle 2 and charge time dropped).

Every fitted model (scaler included) is fit on TRAIN cells only, then scores all cells.

Run from the project root:
    python src/run_baselines.py
Outputs:
    results/results.csv   every metric for every model / N / split / cutoff (rewritten each run)
    results/auc_vs_n.png  the main figure
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from evaluate import RESULTS, evaluate_all, load_labels, log_result

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.csv"
FIGURE = ROOT / "results" / "auc_vs_n.png"


# ---- models: each takes (train features, all features, train labels) and returns scores for all cells
def capacity_slope(tr, al, y):
    return -al["qd_slope"].to_numpy()


def dq_logvar(tr, al, y):
    return al["dq_logvar"].to_numpy()


def _scaled(tr, al):
    sc = StandardScaler().fit(tr)
    return sc.transform(tr), sc.transform(al)


def isolation_forest(tr, al, y):
    Xtr, Xal = _scaled(tr, al)
    m = IsolationForest(n_estimators=500, random_state=0).fit(Xtr)
    return -m.score_samples(Xal)


def lof(tr, al, y):
    Xtr, Xal = _scaled(tr, al)
    m = LocalOutlierFactor(n_neighbors=10, novelty=True).fit(Xtr)
    return -m.score_samples(Xal)


def mahalanobis(tr, al, y):
    Xtr, Xal = _scaled(tr, al)
    return LedoitWolf().fit(Xtr).mahalanobis(Xal)   # shrinkage: only 41 cells for 15 features


def logreg_supervised(tr, al, y):
    Xtr, Xal = _scaled(tr, al)
    m = LogisticRegression(C=0.5, max_iter=5000).fit(Xtr, y)
    return m.predict_proba(Xal)[:, 1]


# Step 6: degradation-only versions. These use just the delta-Q(V) features, which describe how the
# cell is CHANGING. The start-of-life features (IR at cycle 2, charge time, initial capacity) are
# dropped because they describe the cell's starting state / batch, not its degradation.
DQ_COLS = ["dq_logvar", "dq_logmin", "dq_mean", "dq_skew", "dq_kurt"]


def _dq_only(model):
    return lambda tr, al, y: model(tr[DQ_COLS], al[DQ_COLS], y)


MODELS = {
    "capacity_slope": capacity_slope,
    "dq_logvar": dq_logvar,
    "isolation_forest": isolation_forest,
    "lof": lof,
    "mahalanobis": mahalanobis,
    "logreg_SUPERVISED": logreg_supervised,
    "isolation_forest_dq": _dq_only(isolation_forest),
    "lof_dq": _dq_only(lof),
    "mahalanobis_dq": _dq_only(mahalanobis),
    "logreg_SUPERVISED_dq": _dq_only(logreg_supervised),
}


def main():
    feats = pd.read_csv(FEATURES)
    labels = load_labels().set_index("cell_id")
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]
    train_ids = labels.index[labels["split"] == "train"]
    y_train = (labels.loc[train_ids, "cycle_life"] < 550).astype(int).to_numpy()

    if RESULTS.exists():
        RESULTS.unlink()   # start fresh so reruns don't duplicate rows

    for N in sorted(feats["N"].unique()):
        df = feats[feats["N"] == N].set_index("cell_id").loc[labels.index, cols]
        tr = df.loc[train_ids]
        for name, fn in MODELS.items():
            scores = pd.Series(fn(tr, df, y_train), index=df.index)
            log_result(name, N, evaluate_all(scores))
        print(f"N = {N:3d}: all models done")

    r = pd.read_csv(RESULTS)
    order = list(MODELS)

    def table(split, cutoff, metric):
        t = r[(r.split == split) & (r.cutoff == cutoff)].pivot(index="model", columns="N", values=metric)
        return t.loc[order].round(2)

    print("\n=== MAIN (batch-safe) METRICS ===")
    print("\n1. Test set: within-batch rank correlation (0 = none, 1 = perfect order):")
    print(table("test", 550, "rank_corr_within").to_string())
    print("\n2. Batch 3: within-batch rank correlation:")
    print(table("secondary_test", 550, "rank_corr_within").to_string())
    print("\n3. Test set: ROC-AUC for 'bottom 25% of its own batch' (0.5 = random, 1.0 = perfect):")
    print(table("test", 550, "auc_rel").to_string())
    print("\n4. Batch 3: ROC-AUC for 'bottom 25% of its own batch':")
    print(table("secondary_test", 550, "auc_rel").to_string())
    print("\n=== OLD METRIC (confounded with batch on the test set; reference only) ===")
    print("Test set, ROC-AUC at cutoff 550:")
    print(table("test", 550, "auc").to_string())
    print("\nNote: train-set numbers for fitted models are optimistic (they were fit on those cells); "
          "judge models on test and secondary_test.")

    # ---- figure: batch-safe AUC with 95% CIs, test set and batch 3
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in order:
        style = "--" if "SUPERVISED" in name else "-"
        for ax, split in zip(axes, ["test", "secondary_test"]):
            t = r[(r.model == name) & (r.split == split) & (r.cutoff == 550)].sort_values("N")
            ax.plot(t.N, t.auc_rel, style, marker="o", label=name)
            ax.fill_between(t.N, t.auc_rel_lo, t.auc_rel_hi, alpha=0.06)
    for ax, title in zip(axes, ["Test set (batches 1 + 2)", "Secondary test (batch 3)"]):
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.axhline(0.8, color="grey", lw=0.8, ls="--")
        ax.set(title=f"{title}: AUC, bottom 25% of own batch", xlabel="Cycles used (N)",
               ylabel="ROC-AUC", ylim=(0.0, 1.02))
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {RESULTS}\nSaved {FIGURE}")


if __name__ == "__main__":
    main()