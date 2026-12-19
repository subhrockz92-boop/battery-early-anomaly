"""Step 12: is the DIRECTION of the drift shapes useful, and how many labels does it take to use it?

Step 11 found that the drift dQ_N(V) = Q_N(V) - Q_10(V) is almost all two shapes (PC1 = uniform
capacity drop, PC2 = plateau shift), but that PC3, a tiny smooth change in the 3.0-2.0 V tail,
tracks short life with the SAME sign on the training cells and on batch 3.

The PCA is refit exactly as in Step 11 (training cells, cycles 11..100, no labels), and each cell's
drift at cycle N is described by its 5 shape amounts z_N = W dQ_N. Then:

  A. Signed shapes (WEAKLY supervised: one bit of label information each).
     score = sign * z_k, with the sign chosen once so that the training cells' within-batch rank
     correlation with short life is positive. All 5 PCs are reported, so nothing is cherry-picked.

  B. Label efficiency (supervised, but with very few labels).
     Logistic regression on the 5 shape amounts, trained on only k labelled TRAINING cells
     (k = 6, 10, 20, all 41; 30 random draws for each smaller k). Training label = bottom 25% of lifetimes
     within the cell's own batch (the batch-safe label). Compared with the label-free
     dq_logvar_point. Question: how many labels does it take to beat no labels at all?

Run from the project root (after latent_drift.py):
    python src/shape_labels.py
Outputs:
    rows for pc3_signed and pca_lr_SUPERVISED in results/results.csv (rerunning replaces them)
    results/label_efficiency.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate import RESULTS, evaluate, evaluate_all, load_labels, log_result

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
FIGURE = ROOT / "results" / "label_efficiency.png"
REF, K = 10, 5
NS = [20, 30, 40, 50, 60, 80, 100]
NS_QUICK = [30, 40, 60, 100]
KS_SMALL = [6, 10, 20]    # plus "all training cells" (41), added in main()
DRAWS = 30
NEW = ["pc3_signed", "pca_lr_SUPERVISED"]
BASE = "dq_logvar_point"
SPLITS = ["test", "secondary_test"]


def main():
    data = np.load(CURVES, allow_pickle=True)
    ids = data["cell_ids"]
    Q = data["Q"].astype(float)
    dQ = Q - Q[:, REF - 1:REF, :]
    labels = load_labels()
    lab = labels.set_index("cell_id").loc[ids]
    train = (lab["split"] == "train").to_numpy()
    life, batch = lab["cycle_life"].to_numpy(), lab["batch"].to_numpy()
    y_train = lab["short_rel"].to_numpy()[train]

    pca = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2]))
    W = pca.components_
    Z = {N: dQ[:, N - 1, :] @ W.T for N in NS}             # shape amounts, (cells, K)

    def within_train(v):
        return np.nanmean([spearmanr(v[train & (batch == b)], -life[train & (batch == b)]).correlation
                           for b in np.unique(batch[train])])

    def quick(scores, split):
        r = evaluate(pd.Series(scores, index=ids), split, n_boot=0, labels=labels)
        return r["auc_rel"], r["rank_corr_within"]

    # ---- A. signed shapes, quick table for all five (no confidence intervals)
    rows = []
    for k in range(K):
        row = {"shape": f"PC{k + 1}"}
        for N in NS_QUICK:
            s = Z[N][:, k] * np.sign(within_train(Z[N][:, k]))
            row[f"test N={N}"] = quick(s, "test")[0]
            row[f"b3 N={N}"] = quick(s, "secondary_test")[0]
        rows.append(row)
    base_row = {"shape": BASE}
    lv = np.log10((dQ[:, REF:, :]).var(axis=2) + 1e-12)
    for N in NS_QUICK:
        base_row[f"test N={N}"] = quick(lv[:, N - 1 - REF], "test")[0]
        base_row[f"b3 N={N}"] = quick(lv[:, N - 1 - REF], "secondary_test")[0]
    rows.append(base_row)
    print("A. Signed shapes: AUC (bottom 25% of own batch), sign fixed on the training cells")
    print(pd.DataFrame(rows).set_index("shape").round(2).to_string())

    # ---- full evaluation (with CIs) for pc3_signed and the all-labels logistic regression
    if RESULTS.exists():
        r = pd.read_csv(RESULTS)
        r[~r.model.isin(NEW)].to_csv(RESULTS, index=False)

    def fit_lr(idx, N):
        sc = StandardScaler().fit(Z[N][train][idx])
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        m.fit(sc.transform(Z[N][train][idx]), y_train[idx])
        return m.predict_proba(sc.transform(Z[N]))[:, 1]

    all_idx = np.arange(train.sum())
    for N in NS:
        s3 = Z[N][:, 2] * np.sign(within_train(Z[N][:, 2]))
        log_result("pc3_signed", N, evaluate_all(pd.Series(s3, index=ids)))
        log_result("pca_lr_SUPERVISED", N, evaluate_all(pd.Series(fit_lr(all_idx, N), index=ids)))
        print(f"N = {N:3d}: done")

    r = pd.read_csv(RESULTS)
    show = [m for m in [BASE] + NEW if m in set(r.model)]
    for split, name in [("test", "Test set"), ("secondary_test", "Batch 3")]:
        t = r[(r.split == split) & (r.cutoff == 550) & r.model.isin(show)]
        auc = t.pivot(index="model", columns="N", values="auc_rel").reindex(index=show, columns=NS)
        lo = t.pivot(index="model", columns="N", values="auc_rel_lo").reindex(index=show, columns=NS)
        hi = t.pivot(index="model", columns="N", values="auc_rel_hi").reindex(index=show, columns=NS)
        cell = auc.round(2).astype(str) + " [" + lo.round(2).astype(str) + ", " + hi.round(2).astype(str) + "]"
        print(f"\nB. {name}: AUC [95% CI], bottom 25% of own batch")
        print(cell.to_string())

    # ---- C. label efficiency
    pos, neg = np.flatnonzero(y_train == 1), np.flatnonzero(y_train == 0)
    KS = KS_SMALL + [len(y_train)]
    rng = np.random.default_rng(0)
    eff = []
    for N in NS_QUICK:
        for k in KS:
            draws = 1 if k >= len(y_train) else DRAWS
            for d in range(draws):
                if k >= len(y_train):
                    idx = all_idx
                else:
                    n_pos = max(2, round(k * len(pos) / len(y_train)))
                    idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                                          rng.choice(neg, k - n_pos, replace=False)])
                s = fit_lr(idx, N)
                for split in SPLITS:
                    eff.append({"N": N, "k": k, "split": split, "auc": quick(s, split)[0]})
    eff = pd.DataFrame(eff)
    summ = eff.groupby(["split", "N", "k"])["auc"].agg(["mean", "std"]).reset_index()

    print("\nC. Label efficiency: logistic regression on the 5 shape amounts, trained on k labelled cells")
    print("   mean AUC over 30 random draws (std in brackets); last column = label-free dq_logvar_point")
    for split, name in [("test", "Test set"), ("secondary_test", "Batch 3")]:
        t = summ[summ.split == split]
        table = t.pivot(index="N", columns="k", values="mean").round(2).astype(str) + " (" + \
            t.pivot(index="N", columns="k", values="std").round(2).fillna(0).astype(str) + ")"
        table.columns = [f"k={k}" for k in table.columns]
        table["no labels"] = [round(quick(lv[:, N - 1 - REF], split)[0], 2) for N in table.index]
        print(f"\n{name}:")
        print(table.to_string())

    # ---- figure: AUC vs number of labels
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    colors = {30: "#9467bd", 40: "#1f77b4", 60: "#ff7f0e", 100: "#2ca02c"}
    for ax, split, title in [(axes[0], "test", "Test set (batches 1 + 2)"),
                             (axes[1], "secondary_test", "Secondary test (batch 3)")]:
        for N in NS_QUICK:
            t = summ[(summ.split == split) & (summ.N == N)]
            ax.errorbar(t.k, t["mean"], yerr=t["std"].fillna(0), marker="o", capsize=3,
                        color=colors[N], label=f"N = {N}, shapes + labels")
            ax.axhline(quick(lv[:, N - 1 - REF], split)[0], color=colors[N], ls="--", lw=1)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set(title=f"{title}\n(dashed = label-free score at the same N)",
               xlabel="Labelled training cells (k)", xticks=KS, ylim=(0.3, 1.02))
    axes[0].set_ylabel("ROC-AUC, bottom 25% of own batch")
    axes[0].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {FIGURE}")


if __name__ == "__main__":
    main()