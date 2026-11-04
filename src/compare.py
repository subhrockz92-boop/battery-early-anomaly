"""Steps 13 and 14: are the differences between models real? Paired bootstrap tests.

Part 1 (Step 13): every method against the Severson drift formula, dq_logvar.
Part 2 (Step 14): OUR TRAINED MODEL, the PCA drift detector (pca_drift, Step 11), against every
                  other method, including the formula. Positive Delta = our model is better.

The confidence interval of ONE model's AUC is wide (about +-0.15), but two models scored on the
SAME cells are strongly correlated, so their DIFFERENCE can be estimated much more precisely.
For each comparison we resample cells (within each batch, the same cells for both models) and
recompute

    Delta = AUC(model) - AUC(dq_logvar)          (batch-safe AUC, eq. 8)

2000 times. Reported: Delta, its 95% interval, a two-sided bootstrap p-value
p = 2 * min(P(Delta* <= 0), P(Delta* >= 0)), and the Holm-corrected p-value, which controls the
chance of ANY false positive across all the comparisons in a table (we run many tests at once).

Scores are recomputed exactly as in Steps 4, 10 and 12 (same features, same fits on training cells).
Note: logreg_SUPERVISED is trained on the old 550-cycle label, as in Step 4.

Run from the project root:
    python src/compare.py
Outputs:
    results/comparisons.csv            Part 1
    results/comparisons_pca_drift.csv  Part 2
    results/pca_drift_vs_baselines.png Part 2 as a figure (N = 40 and 60)
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate import load_labels
from run_baselines import FEATURES, MODELS
from trajectory import CURVES, logvar_per_cycle, scores_at

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "comparisons.csv"
OUT2 = ROOT / "results" / "comparisons_pca_drift.csv"
FIGURE = ROOT / "results" / "pca_drift_vs_baselines.png"
NS = [20, 40, 60, 100]
BASE = "dq_logvar"
COMPARE = ["pca_drift", "pc3_signed", "pca_lr_SUPERVISED", "dq_logvar_smooth",
           "logreg_SUPERVISED", "isolation_forest", "capacity_slope"]
OURS = "pca_drift"
VERSUS = ["dq_logvar", "dq_logvar_smooth", "pca_lr_SUPERVISED", "logreg_SUPERVISED",
          "isolation_forest", "lof", "mahalanobis", "capacity_slope"]
SPLITS = {"test": "Test set", "secondary_test": "Batch 3"}
N_BOOT = 2000
REF, K = 10, 5


def fast_auc(y, s):
    """AUC via the Mann-Whitney rank formula (ties count one half), NaN if a class is missing."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_within(y, s, batch):
    """Batch-safe AUC (eq. 8): per-batch AUCs weighted by n+ * n-."""
    num = den = 0.0
    for b in np.unique(batch):
        m = batch == b
        p = int(y[m].sum())
        w = p * (int(m.sum()) - p)
        if w:
            num += fast_auc(y[m], s[m]) * w
            den += w
    return num / den if den else np.nan


def paired_test(a, b, y, batch, rng):
    groups = [np.flatnonzero(batch == g) for g in np.unique(batch)]
    delta = auc_within(y, a, batch) - auc_within(y, b, batch)
    boots = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        d = auc_within(y[idx], a[idx], batch[idx]) - auc_within(y[idx], b[idx], batch[idx])
        if np.isfinite(d):
            boots.append(d)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return delta, lo, hi, p


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def all_scores(labels):
    """cell_id-indexed scores for every model at every N in NS."""
    ids = labels["cell_id"].to_numpy()
    lab = labels.set_index("cell_id")
    train_ids = lab.index[lab["split"] == "train"]
    y550 = (lab.loc[train_ids, "cycle_life"] < 550).astype(int).to_numpy()

    feats = pd.read_csv(FEATURES)
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]

    data = np.load(CURVES, allow_pickle=True)
    cid = data["cell_ids"]
    Q = data["Q"].astype(float)
    dQ = Q - Q[:, REF - 1:REF, :]
    lv = logvar_per_cycle(Q)
    clab = lab.loc[cid]
    train = (clab["split"] == "train").to_numpy()
    life, batch = clab["cycle_life"].to_numpy(), clab["batch"].to_numpy()
    y_rel = clab["short_rel"].to_numpy()[train]
    W = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_

    def sign_on_train(v):
        return np.sign(np.nanmean([spearmanr(v[train & (batch == b)], -life[train & (batch == b)]).correlation
                                   for b in np.unique(batch[train])]))

    out = {}
    for N in NS:
        df = feats[feats["N"] == N].set_index("cell_id").loc[ids, cols]
        tr = df.loc[train_ids]
        s = {name: pd.Series(MODELS[name](tr, df, y550), index=ids)
             for name in [BASE, "logreg_SUPERVISED", "isolation_forest", "lof", "mahalanobis",
                          "capacity_slope"]}
        s["dq_logvar_smooth"] = pd.Series(scores_at(lv, N)["dq_logvar_smooth"], index=cid)
        z = dQ[:, N - 1, :] @ W.T
        s["pca_drift"] = pd.Series(np.log10(np.linalg.norm(z, axis=1) + 1e-12), index=cid)
        s["pc3_signed"] = pd.Series(z[:, 2] * sign_on_train(z[:, 2]), index=cid)
        sc = StandardScaler().fit(z[train])
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(z[train]), y_rel)
        s["pca_lr_SUPERVISED"] = pd.Series(m.predict_proba(sc.transform(z))[:, 1], index=cid)
        out[N] = s
    return out


def run_table(scores, labels, reference, others, rng, ours_first):
    """Paired tests of `others` against `reference`. ours_first: Delta = AUC(reference) - AUC(other)."""
    rows = []
    for split in SPLITS:
        d = labels[labels["split"] == split]
        y, batch, ids = d["short_rel"].to_numpy(), d["batch"].to_numpy(), d["cell_id"]
        for N in NS:
            ref = scores[N][reference].loc[ids].to_numpy()
            for name in others:
                other = scores[N][name].loc[ids].to_numpy()
                a, b = (ref, other) if ours_first else (other, ref)
                delta, lo, hi, p = paired_test(a, b, y, batch, rng)
                rows.append({"split": split, "model": name, "N": N, "delta": delta,
                             "lo": lo, "hi": hi, "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = res.groupby("split")["p"].transform(holm)
    return res


def print_table(res, order, title):
    for split, name in SPLITS.items():
        t = res[res.split == split].copy()
        t["cell"] = (t.delta.map("{:+.2f}".format) + " [" + t.lo.map("{:+.2f}".format) + ", "
                     + t.hi.map("{:+.2f}".format) + "]" + np.where(t.p_holm < 0.05, " *", "  "))
        print(f"\n{name}: {title}, 95% interval   (* = significant after Holm correction)")
        print(t.pivot(index="model", columns="N", values="cell").reindex(order).to_string())
        print("   Holm-corrected p-values:")
        print(t.pivot(index="model", columns="N", values="p_holm").reindex(order).round(3).to_string())


def main():
    labels = load_labels()
    scores = all_scores(labels)
    rng = np.random.default_rng(0)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 30, "PART 1: every method vs the drift formula (dq_logvar)", "=" * 30)
    res1 = run_table(scores, labels, BASE, COMPARE, rng, ours_first=False)
    res1.to_csv(OUT, index=False)
    print_table(res1, COMPARE, f"AUC(model) - AUC({BASE})")

    print("\n" + "=" * 30, f"PART 2: OUR MODEL ({OURS}) vs every other method", "=" * 30)
    res2 = run_table(scores, labels, OURS, VERSUS, rng, ours_first=True)
    res2.to_csv(OUT2, index=False)
    print_table(res2, VERSUS, f"AUC({OURS}) - AUC(model)   [positive = our model is better]")

    # also print our model's own AUCs, so the table has absolute numbers too
    print(f"\n{OURS}: batch-safe AUC on its own")
    own = []
    for split, name in SPLITS.items():
        d = labels[labels["split"] == split]
        y, batch, ids = d["short_rel"].to_numpy(), d["batch"].to_numpy(), d["cell_id"]
        own.append({"split": name, **{f"N={N}": round(auc_within(y, scores[N][OURS].loc[ids].to_numpy(), batch), 2)
                                       for N in NS}})
    print(pd.DataFrame(own).set_index("split").to_string())

    # ---- forest plot of Part 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    ypos = np.arange(len(VERSUS))[::-1]
    for ax, (split, name) in zip(axes, SPLITS.items()):
        for N, off, color in [(40, 0.15, "#1f77b4"), (60, -0.15, "#ff7f0e")]:
            t = res2[(res2.split == split) & (res2.N == N)].set_index("model").loc[VERSUS]
            ax.errorbar(t.delta, ypos + off, xerr=[t.delta - t.lo, t.hi - t.delta], fmt="o",
                        color=color, capsize=3, label=f"N = {N}")
            for yy, (_, row) in zip(ypos + off, t.iterrows()):
                if row.p_holm < 0.05:
                    ax.text(row.hi + 0.02, yy, "*", va="center", fontsize=14, color=color)
        ax.axvline(0, color="grey", lw=1)
        t_all = res2[(res2.split == split) & res2.N.isin([40, 60])]
        ax.set_xlim(min(-0.1, t_all.lo.min() - 0.05), t_all.hi.max() + 0.12)
        ax.set(title=f"{name}: AUC({OURS}) - AUC(other)\nright of 0 = our model better",
               xlabel="Difference in batch-safe AUC (95% interval)")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(VERSUS)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {OUT}\nSaved {OUT2}\nSaved {FIGURE}")


if __name__ == "__main__":
    main()