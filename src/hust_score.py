"""Step 17: score HUST exactly as pre-registered in HYPOTHESES.md (commit 71d49c2) and test H1-H5.

Nothing here is tuned on HUST: every setting below is the one written in HYPOTHESES.md.

  Label     short-lived = cycle life in the bottom 25% of the 77 HUST cells (one batch)
  Curves    primary charge1c; secondary dis_stage3; exploratory charge5c   (from hust_curves.py)
  Methods   pca_drift (ours): PCA, K = 5, on drift curves Q_k - Q_10 (k = 11..200), 5-fold
                              cross-fitted (seed 0); score = log ||W (Q_N - Q_10)||
            dq_logvar:        log10 Var_V(Q_N - Q_10), no fitting
            isolation_forest: 500 trees, seed 0, on 5 drift statistics, standardised, cross-fitted
            capacity_slope:   -(slope of discharge capacity over cycles 2..N)
  Metrics   ROC-AUC with 95% bootstrap interval (2000), Spearman rho(score, short life);
            paired bootstrap of AUC differences (2000) with Holm across H2-H4
  N         20, 30, 50, 100, 150, 200; primary checkpoint N = 100

The first run reads the discharge capacity of cycles 1..200 from the cell files (a few minutes)
and caches it in data/processed/hust_capacity.npz.

Run from the project root:
    python src/hust_score.py
Outputs:
    results/hust_results.csv, results/hust_auc_vs_n.png
"""
import gc
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, rankdata, skew, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
HUST = ROOT / "data" / "hust"
CURVES = ROOT / "data" / "processed" / "hust_curves.npz"
CAPACITY = ROOT / "data" / "processed" / "hust_capacity.npz"
OUT = ROOT / "results" / "hust_results.csv"
FIGURE = ROOT / "results" / "hust_auc_vs_n.png"

PREREG = "71d49c2"
NS = [20, 30, 50, 100, 150, 200]
PRIMARY_N, SECONDARY_N = 100, 200
REF, K, FOLDS, SEED, N_BOOT = 10, 5, 5, 0, 2000
CURVE_ORDER = ["charge1c", "dis_stage3", "charge5c"]
METHODS = ["pca_drift", "dq_logvar", "isolation_forest", "capacity_slope"]


# ---------------------------------------------------------------- data
def fill_edges(Q):
    """Fill values still missing at the edge of the voltage grid with the nearest valid value."""
    flat = pd.DataFrame(Q.reshape(-1, Q.shape[-1]))
    return flat.ffill(axis=1).bfill(axis=1).to_numpy().reshape(Q.shape)


def load_capacity(ids):
    if not CAPACITY.exists():
        print("Reading discharge capacity of cycles 1..200 from the cell files (first run only)...")
        files = sorted(p for p in HUST.rglob("*.pkl")
                       if "__MACOSX" not in p.parts and not p.name.startswith("._"))
        caps = {}
        for f in files:
            with open(f, "rb") as fh:
                obj = pickle.load(fh)
            name = next(iter(obj))
            dq = obj[name]["dq"]
            caps[name] = np.array([dq.get(c, np.nan) for c in range(1, 201)], dtype=float)
            del obj
            gc.collect()
        np.savez_compressed(CAPACITY, cell_ids=np.array(list(caps)), cap=np.vstack(list(caps.values())))
    d = np.load(CAPACITY, allow_pickle=True)
    order = {c: i for i, c in enumerate(d["cell_ids"])}
    return d["cap"][[order[c] for c in ids]]


# ---------------------------------------------------------------- metrics
def auc(y, s):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_ci(y, s, rng):
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        a = auc(y[i], s[i])
        if np.isfinite(a):
            boots.append(a)
    return auc(y, s), *np.percentile(boots, [2.5, 97.5])


def paired(y, a, b, rng):
    d0 = auc(y, a) - auc(y, b)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        d = auc(y[i], a[i]) - auc(y[i], b[i])
        if np.isfinite(d):
            boots.append(d)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return d0, lo, hi, p


def holm(p):
    p = np.asarray(p, float)
    adj, running = np.empty_like(p), 0.0
    for rank, j in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[j])
        adj[j] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- scores
def drift_stats(x):
    return np.column_stack([np.log10(x.var(axis=1) + 1e-12),
                            np.log10(np.abs(x.min(axis=1)) + 1e-12),
                            x.mean(axis=1), skew(x, axis=1), kurtosis(x, axis=1)])


def all_scores(Q, cap):
    """scores[N][method] for one curve type, with 5-fold cross-fitting for the fitted methods."""
    dQ = Q - Q[:, REF - 1:REF, :]
    folds = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(np.arange(len(Q))))
    out = {}
    for N in NS:
        x = dQ[:, N - 1, :]
        s = {m: np.full(len(Q), np.nan) for m in METHODS}
        s["dq_logvar"] = np.log10(x.var(axis=1) + 1e-12)
        cyc = np.arange(2, N + 1)
        s["capacity_slope"] = -np.array([np.polyfit(cyc[np.isfinite(c)], c[np.isfinite(c)], 1)[0]
                                         for c in cap[:, 1:N]])
        stats = drift_stats(x)
        for tr, te in folds:
            W = PCA(n_components=K, random_state=SEED).fit(dQ[tr, REF:, :].reshape(-1, dQ.shape[2])).components_
            s["pca_drift"][te] = np.log10(np.linalg.norm(x[te] @ W.T, axis=1) + 1e-12)
            sc = StandardScaler().fit(stats[tr])
            iso = IsolationForest(n_estimators=500, random_state=SEED).fit(sc.transform(stats[tr]))
            s["isolation_forest"][te] = -iso.score_samples(sc.transform(stats[te]))
        out[N] = s
    return out


# ---------------------------------------------------------------- main
def main():
    data = np.load(CURVES, allow_pickle=True)
    ids = data["cell_ids"]
    life = data["n_cycles_stored"].astype(float)
    y = (life <= np.quantile(life, 0.25)).astype(int)
    cap = load_capacity(ids)
    print(f"HUST: {len(ids)} cells, {y.sum()} short-lived (cycle life <= {np.quantile(life, 0.25):.0f}); "
          f"pre-registration commit {PREREG}")

    rng = np.random.default_rng(SEED)
    rows, scores_by_curve = [], {}
    for curve in CURVE_ORDER:
        Q = fill_edges(data[f"Q_{curve}"].astype(float))
        sc = all_scores(Q, cap)
        scores_by_curve[curve] = sc
        for N in NS:
            for m in METHODS:
                a, lo, hi = auc_ci(y, sc[N][m], rng)
                rho = spearmanr(sc[N][m], -life).correlation
                rows.append({"curve": curve, "N": N, "method": m, "auc": a, "lo": lo, "hi": hi, "rho": rho})
        print(f"  {curve}: scored")
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)

    # ---- tables: AUC [95% CI] for every curve, method and N
    for curve in CURVE_ORDER:
        t = res[res.curve == curve].copy()
        t["cell"] = t.auc.map("{:.2f}".format) + " [" + t.lo.map("{:.2f}".format) + ", " + t.hi.map("{:.2f}".format) + "]"
        tag = {"charge1c": "PRIMARY", "dis_stage3": "secondary", "charge5c": "exploratory"}[curve]
        print(f"\nAUC [95% CI], curve {curve} ({tag}):")
        print(t.pivot(index="method", columns="N", values="cell").reindex(METHODS).to_string())

    # ---- the pre-registered tests
    def tests(curve, N):
        s = scores_by_curve[curve][N]
        r = {"H1": auc_ci(y, s["pca_drift"], rng)}
        pairs = {"H2": "dq_logvar", "H3": "isolation_forest", "H4": "capacity_slope"}
        comp = {h: paired(y, s["pca_drift"], s[m], rng) for h, m in pairs.items()}
        adj = dict(zip(comp, holm([c[3] for c in comp.values()])))
        return r, comp, adj

    for curve, N, label in [("charge1c", PRIMARY_N, "PRE-REGISTERED TESTS (primary curve, N = 100)"),
                            ("charge1c", SECONDARY_N, "secondary: primary curve, N = 200"),
                            ("dis_stage3", PRIMARY_N, "secondary: dis_stage3, N = 100")]:
        r, comp, adj = tests(curve, N)
        a, lo, hi = r["H1"]
        print(f"\n===== {label} =====")
        print(f"H1  our model detects short life:   AUC {a:.2f} [{lo:.2f}, {hi:.2f}]  -> "
              f"{'PASS' if lo > 0.5 else 'FAIL'} (needs interval above 0.5)")
        d, l2, h2, _ = comp["H2"]
        print(f"H2  matches dq_logvar:              diff {d:+.2f} [{l2:+.2f}, {h2:+.2f}]  -> "
              f"{'PASS' if l2 >= -0.10 and h2 <= 0.10 else 'FAIL'} (needs interval within +-0.10)")
        for h, name in [("H3", "Isolation Forest"), ("H4", "capacity slope")]:
            d, l3, h3, _ = comp[h]
            print(f"{h}  beats {name + ':':<26}diff {d:+.2f} [{l3:+.2f}, {h3:+.2f}], p_Holm {adj[h]:.3f}  -> "
                  f"{'PASS' if d > 0 and adj[h] < 0.05 else 'FAIL'}")
        if curve == "charge1c" and N == PRIMARY_N:
            ours = res[(res.curve == "charge1c") & (res.method == "pca_drift")].set_index("N")["auc"]
            hit = [n for n in NS if ours[n] >= 0.8]
            print(f"H5  AUC >= 0.8 by N = 200:            first N = {hit[0] if hit else 'none'}  -> "
                  f"{'PASS' if hit else 'FAIL'}   (AUC by N: "
                  + ", ".join(f"{n}: {ours[n]:.2f}" for n in NS) + ")")

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, curve in zip(axes, ["charge1c", "dis_stage3"]):
        for m in METHODS:
            t = res[(res.curve == curve) & (res.method == m)].sort_values("N")
            style = dict(lw=2.5) if m == "pca_drift" else dict(lw=1.2)
            ax.plot(t.N, t.auc, marker="o", label=m, **style)
            ax.fill_between(t.N, t.lo, t.hi, alpha=0.08)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.axhline(0.8, color="grey", lw=0.8, ls="--")
        ax.axvline(PRIMARY_N, color="grey", lw=0.6)
        ax.set(title=f"HUST, {curve}" + (" (primary)" if curve == "charge1c" else " (secondary)"),
               xlabel="Cycles used (N)", ylim=(0.0, 1.02))
    axes[0].set_ylabel("ROC-AUC, bottom 25% of lifetimes")
    axes[0].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    print(f"\nSaved {OUT}\nSaved {FIGURE}")


if __name__ == "__main__":
    main()