"""Step 18 (EXPLORATORY, done after seeing the HUST results): why does the Severson formula fail on
HUST while our PCA drift model works?

Any drift curve x(V) = Q_N(V) - Q_10(V) splits into
    a uniform shift   m = mean over V of x        (the whole curve moving: plain capacity change)
    a shape change    x - m                       (everything else)
The formula dq_logvar = log Var_V(x) subtracts the mean first, so it sees ONLY the shape change.
Our pca_drift measures the full size of x in the learned shapes, shift included.

Four scores, none using labels:
    shape_only   log10 Var_V(x)                    (= dq_logvar, the formula)
    shift_only   -m                                (signed by physics: capacity loss -> higher)
    full_size    log10 mean_V(x^2)                 (= shift^2 + shape variance)
    pca_drift    our model (Severson: PCA fit on the 41 training cells;
                            HUST: 5-fold cross-fitted, exactly as in hust_score.py)

Reported: the share of the drift that is uniform shift, the AUC of each score on Severson
(batch-safe AUC, test set and batch 3) and HUST (charge1c, dis_stage3), and how closely
pca_drift follows each of the other scores (Spearman rank correlation).

Run from the project root (after hust_score.py):
    python src/why_drift.py
Output:
    results/why_drift.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from compare import auc_within
from evaluate import load_labels
from hust_score import CURVES as HUST_CURVES, all_scores, auc, fill_edges, load_capacity

ROOT = Path(__file__).resolve().parents[1]
SEV_CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
FIGURE = ROOT / "results" / "why_drift.png"
REF, K = 10, 5
SCORES = ["shape_only", "shift_only", "full_size", "pca_drift"]


def simple_scores(x):
    m = x.mean(axis=1)
    return {"shape_only": np.log10(x.var(axis=1) + 1e-12),
            "shift_only": -m,
            "full_size": np.log10((x ** 2).mean(axis=1) + 1e-12)}


def shift_share(x):
    """Median over cells of the share of the drift's energy that is the uniform shift."""
    m = x.mean(axis=1)
    return float(np.median(m ** 2 / ((x ** 2).mean(axis=1) + 1e-12)))


def main():
    settings = {}      # name -> dict(scores=..., evaluate=function(score array) -> AUC, share=...)

    # ---- Severson
    sev = np.load(SEV_CURVES, allow_pickle=True)
    Q = sev["Q"].astype(float)
    dQ = Q - Q[:, REF - 1:REF, :]
    labels = load_labels().set_index("cell_id").loc[sev["cell_ids"]]
    split = labels["split"].to_numpy()
    train = split == "train"
    y_rel, batch = labels["short_rel"].to_numpy(), labels["batch"].to_numpy()
    W = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_
    for N in [40, 60, 100]:
        x = dQ[:, N - 1, :]
        s = simple_scores(x)
        s["pca_drift"] = np.log10(np.linalg.norm(x @ W.T, axis=1) + 1e-12)
        for sp, nm in [("test", "Severson test"), ("secondary_test", "Severson batch 3")]:
            m = split == sp
            settings[f"{nm}, N={N}"] = {
                "scores": {k: v[m] for k, v in s.items()},
                "auc": lambda v, m=m: auc_within(y_rel[m], v, batch[m]),
                "share": shift_share(x[m])}

    # ---- HUST
    hu = np.load(HUST_CURVES, allow_pickle=True)
    life = hu["n_cycles_stored"].astype(float)
    y = (life <= np.quantile(life, 0.25)).astype(int)
    cap = load_capacity(hu["cell_ids"])
    for curve in ["charge1c", "dis_stage3"]:
        Qh = fill_edges(hu[f"Q_{curve}"].astype(float))
        dQh = Qh - Qh[:, REF - 1:REF, :]
        ours = all_scores(Qh, cap)
        for N in [100, 150, 200]:
            x = dQh[:, N - 1, :]
            s = simple_scores(x)
            s["pca_drift"] = ours[N]["pca_drift"]
            settings[f"HUST {curve}, N={N}"] = {"scores": s, "auc": lambda v: auc(y, v),
                                                "share": shift_share(x)}

    # ---- tables
    rows, corr = [], []
    for name, st in settings.items():
        row = {"setting": name, "shift share of drift": round(st["share"], 2)}
        row.update({k: round(st["auc"](st["scores"][k]), 2) for k in SCORES})
        rows.append(row)
        corr.append({"setting": name, **{f"pca_drift vs {k}": round(spearmanr(st["scores"]["pca_drift"],
                                                                                st["scores"][k]).correlation, 2)
                                          for k in SCORES[:3]}})
    t = pd.DataFrame(rows).set_index("setting")
    pd.set_option("display.width", 200)
    print("AUC of each score (Severson: batch-safe AUC; HUST: AUC, bottom 25% of lifetimes)")
    print("'shift share' = median share of the drift that is a uniform shift of the whole curve\n")
    print(t.to_string())
    print("\nHow closely our model follows each simple score (Spearman rank correlation across cells):\n")
    print(pd.DataFrame(corr).set_index("setting").to_string())

    # ---- figure: four headline settings
    show = ["Severson test, N=60", "Severson batch 3, N=60", "HUST charge1c, N=100", "HUST dis_stage3, N=100"]
    show = [s for s in show if s in t.index]
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.2
    colors = {"shape_only": "#ff7f0e", "shift_only": "#2ca02c", "full_size": "#9467bd", "pca_drift": "#1f77b4"}
    labels_ = {"shape_only": "shape only (Severson formula)", "shift_only": "uniform shift only",
               "full_size": "full size (shift + shape)", "pca_drift": "our PCA drift model"}
    for j, k in enumerate(SCORES):
        ax.bar(np.arange(len(show)) + (j - 1.5) * w, t.loc[show, k], w, color=colors[k], label=labels_[k])
    for i, s in enumerate(show):
        ax.text(i, 1.03, f"shift share {t.loc[s, 'shift share of drift']:.2f}", ha="center", fontsize=9)
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(show)), show)
    ax.set(ylim=(0, 1.1), ylabel="AUC", title="Which part of the drift carries the wear signal? (exploratory)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {FIGURE}")


if __name__ == "__main__":
    main()