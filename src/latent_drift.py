"""Step 11: does the SHAPE of the discharge-curve drift carry information beyond its size?

So far the best score is the variance of the drift dQ_N(V) = Q_N(V) - Q_10(V): one number that
measures how MUCH a cell's curve has moved. Here we learn a set of basic drift SHAPES with PCA
(a linear autoencoder) and describe each cell's drift by how much of each shape it contains.

  1. Fit PCA on the drift curves dQ_k (cycles k = 11..100) of the 41 TRAINING cells only.
     No labels are used. Each principal component is one typical drift shape over voltage.
  2. For every cell and N, project its drift dQ_N onto the K shapes: z_N = W dQ_N
     (z = 0 means "no change since cycle 10", so each cell is still compared only with itself).
  3. Turn z_N into a score in three ways:
       pca_drift        log ||z_N||                  size of the drift inside the learned shapes
       pca_drift_white  log ||z_N / sqrt(lambda)||   every shape weighted equally (lambda = PC
                                                     variance), so rare shapes count as much as
                                                     the common one
       pca_resid        log ||dQ_N - W^T z_N||       the part of the drift the shapes can't explain

Test cells only ever contribute cycles <= N. Labels are used only inside evaluate(), plus one
ANALYSIS table (which shapes track lifetime on the training cells), which picks nothing.

Run from the project root (after make_curves.py and trajectory.py):
    python src/latent_drift.py
Outputs:
    rows added to results/results.csv (rerunning replaces them)
    results/latent_drift.png   the learned shapes + AUC vs N
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from evaluate import RESULTS, evaluate_all, load_labels, log_result

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
FIGURE = ROOT / "results" / "latent_drift.png"
NS = [20, 30, 40, 50, 60, 80, 100]
REF = 10
K = 5                     # number of drift shapes kept
NEW = ["pca_drift", "pca_drift_white", "pca_resid"]
COMPARE = "dq_logvar_point"   # the Step 10 single-cycle score, same data, for comparison


def main():
    data = np.load(CURVES, allow_pickle=True)
    ids = data["cell_ids"]
    voltage = data["voltage"]
    Q = data["Q"].astype(float)
    dQ = Q - Q[:, REF - 1:REF, :]                 # drift at every cycle, shape (cells, cycles, points)

    labels = load_labels().set_index("cell_id").loc[ids]
    train = (labels["split"] == "train").to_numpy()

    # 1. learn drift shapes from the training cells only
    X_train = dQ[train, REF:, :].reshape(-1, dQ.shape[2])          # cycles 11..100
    pca = PCA(n_components=K).fit(X_train)
    W, lam = pca.components_, pca.explained_variance_
    cum = np.cumsum(pca.explained_variance_ratio_)
    print(f"PCA on {X_train.shape[0]} training drift curves; variance explained by the first "
          + ", ".join(f"{k + 1}: {c:.1%}" for k, c in enumerate(cum)))

    if RESULTS.exists():
        r = pd.read_csv(RESULTS)
        r[~r.model.isin(NEW)].to_csv(RESULTS, index=False)

    z_at = {}
    for N in NS:
        x = dQ[:, N - 1, :]                        # each cell's drift at cycle N
        z = x @ W.T                                # projection; z = 0 for "no change"
        z_at[N] = z
        resid = x - z @ W
        scores = {
            "pca_drift": np.log10(np.linalg.norm(z, axis=1) + 1e-12),
            "pca_drift_white": np.log10(np.linalg.norm(z / np.sqrt(lam), axis=1) + 1e-12),
            "pca_resid": np.log10(np.linalg.norm(resid, axis=1) + 1e-12),
        }
        for name, s in scores.items():
            log_result(name, N, evaluate_all(pd.Series(s, index=ids)))
        print(f"N = {N:3d}: done")

    # ---- analysis: which shapes track lifetime? (Spearman with SHORT life, within each batch, averaged)
    life = labels["cycle_life"].to_numpy()
    batch = labels["batch"].to_numpy()
    split = labels["split"].to_numpy()

    def within(v, mask):
        rs = [spearmanr(v[mask & (batch == b)], -life[mask & (batch == b)]).correlation
              for b in np.unique(batch[mask])]
        return np.nanmean(rs)

    rows = []
    for k in range(K):
        row = {"shape": f"PC{k + 1}", "variance": f"{pca.explained_variance_ratio_[k]:.1%}"}
        for N in [40, 60, 100]:
            row[f"train N={N}"] = within(z_at[N][:, k], split == "train")
            row[f"batch3 N={N}"] = within(z_at[N][:, k], split == "secondary_test")
        rows.append(row)
    print("\nAnalysis: within-batch rank correlation of each shape's amount with short life")
    print("(sign of a PC is arbitrary; what matters is its size and whether it AGREES between train and batch 3)")
    print(pd.DataFrame(rows).set_index("shape").round(2).to_string())

    # ---- results tables
    r = pd.read_csv(RESULTS)
    show = [m for m in [COMPARE] + NEW if m in set(r.model)]

    def table(split_name, metric):
        t = r[(r.split == split_name) & (r.cutoff == 550) & r.model.isin(show)]
        return t.pivot(index="model", columns="N", values=metric).reindex(index=show, columns=NS).round(2)

    print(f"\n({COMPARE} = the Step 10 single-cycle variance score, for comparison)")
    print("\n1. Test set: AUC, bottom 25% of own batch:")
    print(table("test", "auc_rel").to_string())
    print("\n2. Batch 3: AUC, bottom 25% of own batch:")
    print(table("secondary_test", "auc_rel").to_string())
    print("\n3. Test set: within-batch rank correlation:")
    print(table("test", "rank_corr_within").to_string())
    print("\n4. Batch 3: within-batch rank correlation:")
    print(table("secondary_test", "rank_corr_within").to_string())

    # ---- figure: shapes + AUC vs N
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for k in range(min(K, 4)):
        axes[0].plot(voltage, W[k], label=f"PC{k + 1} ({pca.explained_variance_ratio_[k]:.0%})")
    axes[0].axhline(0, color="grey", lw=0.6)
    axes[0].invert_xaxis()
    axes[0].set(title="Learned drift shapes (training cells)", xlabel="Voltage (V)", ylabel="weight")
    axes[0].legend(fontsize=9)
    for ax, split_name, title in [(axes[1], "test", "Test set (batches 1 + 2)"),
                                  (axes[2], "secondary_test", "Secondary test (batch 3)")]:
        for name in show:
            t = r[(r.model == name) & (r.split == split_name) & (r.cutoff == 550) & r.N.isin(NS)].sort_values("N")
            style = dict(color="black", ls="--") if name == COMPARE else {}
            ax.plot(t.N, t.auc_rel, marker="o", label=name, **style)
            ax.fill_between(t.N, t.auc_rel_lo, t.auc_rel_hi, alpha=0.06, color=style.get("color"))
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.axhline(0.8, color="grey", lw=0.8, ls="--")
        ax.set(title=f"{title}: AUC, bottom 25% of own batch", xlabel="Cycles used (N)",
               ylabel="ROC-AUC", ylim=(0.0, 1.02))
    axes[1].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {FIGURE}")


if __name__ == "__main__":
    main()