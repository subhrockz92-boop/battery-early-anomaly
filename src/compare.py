"""Step 13: are the differences between models real? Paired bootstrap tests against dq_logvar.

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
Output:
    results/comparisons.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate import load_labels
from run_baselines import FEATURES, MODELS
from trajectory import CURVES, logvar_per_cycle, scores_at

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "comparisons.csv"
NS = [20, 40, 60, 100]
BASE = "dq_logvar"
COMPARE = ["pc3_signed", "pca_lr_SUPERVISED", "dq_logvar_smooth",
           "logreg_SUPERVISED", "isolation_forest", "capacity_slope"]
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
             for name in [BASE, "logreg_SUPERVISED", "isolation_forest", "capacity_slope"]}
        s["dq_logvar_smooth"] = pd.Series(scores_at(lv, N)["dq_logvar_smooth"], index=cid)
        z = dQ[:, N - 1, :] @ W.T
        s["pc3_signed"] = pd.Series(z[:, 2] * sign_on_train(z[:, 2]), index=cid)
        sc = StandardScaler().fit(z[train])
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(z[train]), y_rel)
        s["pca_lr_SUPERVISED"] = pd.Series(m.predict_proba(sc.transform(z))[:, 1], index=cid)
        out[N] = s
    return out


def main():
    labels = load_labels()
    scores = all_scores(labels)
    rng = np.random.default_rng(0)

    rows = []
    for split in SPLITS:
        d = labels[labels["split"] == split]
        y, batch, ids = d["short_rel"].to_numpy(), d["batch"].to_numpy(), d["cell_id"]
        for N in NS:
            base = scores[N][BASE].loc[ids].to_numpy()
            for name in COMPARE:
                delta, lo, hi, p = paired_test(scores[N][name].loc[ids].to_numpy(), base, y, batch, rng)
                rows.append({"split": split, "model": name, "N": N, "delta": delta,
                             "lo": lo, "hi": hi, "p": p})
        print(f"{SPLITS[split]}: done")

    res = pd.DataFrame(rows)
    res["p_holm"] = res.groupby("split")["p"].transform(holm)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)

    for split, name in SPLITS.items():
        t = res[res.split == split].copy()
        t["cell"] = (t.delta.map("{:+.2f}".format) + " [" + t.lo.map("{:+.2f}".format) + ", "
                     + t.hi.map("{:+.2f}".format) + "]" + np.where(t.p_holm < 0.05, " *", "  "))
        print(f"\n{name}: AUC(model) - AUC({BASE}), 95% interval   (* = significant after Holm correction)")
        print(t.pivot(index="model", columns="N", values="cell").reindex(COMPARE).to_string())
        print("   raw p-values:")
        print(t.pivot(index="model", columns="N", values="p").reindex(COMPARE).round(3).to_string())
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()