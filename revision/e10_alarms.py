"""E10 (R22, R23, R25): conformal alarms in detail, the inverted drift formula on HUST, and detection time.

Alarms exactly as src/alarms.py: conformal p = (1 + #{normal calibration cells with score >= s}) / (n + 1),
alarm if p <= alpha. Severson calibration = the normal training cells (batches 1-2); HUST = the normal cells of
the other 4 folds (same folds as the pre-registered model). Our score only.
 1. calibration size n and p-value resolution 1/(n + 1) for every setting (R25)
 2. alpha in {5, 10, 20 %}: caught / short-lived and false alarms / normal, for test and validation at
    N in {40, 60, 100} and HUST at N in {50, 100, 150, 200} (R25)
 3. HUST (exploratory, not pre-registered): AUC [95% CI] of the NEGATED drift formula at every N, with the
    shape-only (= formula) and shift-only parts (R22)
 4. detection time (R23): for every short-lived cell, the first N on the grid (Severson 20, 30, ..., 100;
    HUST 20, 30, ..., 200) at which the alpha = 10 % alarm fires, as a share of the cell's lifetime; median and
    IQR over detected cells, number never detected, and the share of normal cells that are alarmed at least
    once on the same grid (looking repeatedly raises false alarms).
Outputs: results/revision/E10_alarms.csv, results/revision/E10_detection_time.csv (per-cell rows + summaries)
Run:  python revision/e10_alarms.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import alarms as A  # noqa: E402
import hust_score as H  # noqa: E402

REF, K = 10, 5
ALPHAS = [0.05, 0.10, 0.20]
EXPLOR = "exploratory (not pre-registered)"
SEV_GRID = list(range(20, 101, 10))
HUST_GRID = list(range(20, 201, 10))


def severson_scores():
    Q, cid, _ = common.sev_q200()
    dQ = Q - Q[:, REF - 1:REF, :]
    L = stats.labels().set_index("cell_id").loc[cid]
    train = (L.split == "train").to_numpy()
    W = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_
    return {N: np.log10(np.linalg.norm(dQ[:, N - 1, :] @ W.T, axis=1) + 1e-12) for N in range(11, 101)}, L


def hust_scores():
    """Cross-fitted pca_drift for any N: W per fold depends only on the fold (cycles 11..200), as src/hust_score.py."""
    h = common.hust_data()
    Qh = h["Q"]["charge1c"]
    dQ = Qh - Qh[:, REF - 1:REF, :]
    Ws = [PCA(n_components=K, random_state=H.SEED).fit(dQ[tr, REF:, :].reshape(-1, dQ.shape[2])).components_
          for tr, _ in h["folds"]]
    out = {}
    for N in range(11, 201):
        s = np.empty(len(Qh))
        for W, (tr, te) in zip(Ws, h["folds"]):
            s[te] = np.log10(np.linalg.norm(dQ[te, N - 1, :] @ W.T, axis=1) + 1e-12)
        out[N] = s
    ref = H.all_scores(Qh, h["cap"])
    for N in H.NS:
        assert np.allclose(out[N], ref[N]["pca_drift"]), N
    return out, h


def sev_p(S, L, N, split):
    tr = (L.split == "train").to_numpy()
    short = L.short_rel.to_numpy().astype(bool)
    cal = S[N][tr & ~short]
    m = (L.split == split).to_numpy()
    return A.p_values(cal, S[N][m]), short[m], len(cal)


def hust_p(Sh, h, N):
    short = h["y"].astype(bool)
    p = np.empty(len(short))
    ns = []
    for tr, te in h["folds"]:
        cal = Sh[N][tr][~short[tr]]
        p[te] = A.p_values(cal, Sh[N][te])
        ns.append(len(cal))
    return p, short, ns


def main():
    reg = Registry("E10_alarms")
    det = Registry("E10_detection_time")
    S, L = severson_scores()
    Sh, h = hust_scores()
    life_sev = L.cycle_life.to_numpy()

    # 1 + 2: alarm table and calibration size
    settings = [("severson", sp, N) for sp in ["test", "validation"] for N in [40, 60, 100]] + \
               [("hust", "hust", N) for N in [50, 100, 150, 200]]
    for ds, sp, N in settings:
        if ds == "severson":
            p, y, n = sev_p(S, L, N, sp)
            nmin = nmax = n
            note = "calibration: normal training cells (batches 1-2)"
        else:
            p, y, ns = hust_p(Sh, h, N)
            nmin, nmax = min(ns), max(ns)
            note = "calibration: normal cells of the other 4 folds; alarms were not pre-registered"
        reg.add("pca_drift", "n_calibration_min", nmin, dataset=ds, split=sp, N=N, notes=note)
        reg.add("pca_drift", "n_calibration_max", nmax, dataset=ds, split=sp, N=N, notes=note)
        reg.add("pca_drift", "p_resolution", 1 / (nmax + 1), dataset=ds, split=sp, N=N,
                notes="smallest step of the conformal p-value, 1/(n+1), for the largest calibration set")
        for a in ALPHAS:
            c = A.counts(p, y, a)
            key = f"alpha={a:.2f}"
            for metric, v in [("alarm_hits", c["hits"]), ("alarm_n_short", int(y.sum())),
                              ("alarm_false", c["false_alarms"]), ("alarm_n_normal", int((~y).sum())),
                              ("alarm_caught_pct", c["caught (%)"]), ("alarm_false_pct", c["false-alarm rate (%)"])]:
                reg.add("pca_drift", metric, v, dataset=ds, split=sp, N=N, key=key, notes=note)

    # 3: inverted drift formula and its two parts on HUST
    Qh = h["Q"]["charge1c"]
    dQh = Qh - Qh[:, REF - 1:REF, :]
    for N in H.NS:
        x = dQh[:, N - 1, :]
        sc = {"dq_logvar": np.log10(x.var(axis=1) + 1e-12)}
        sc["dq_logvar_negated"] = -sc["dq_logvar"]
        sc["shift_only"] = -x.mean(axis=1)
        sc["pca_drift"] = Sh[N]
        res = stats.joint_bootstrap(sc, h["y"], np.ones(len(h["y"])))
        for _, r in res.iterrows():
            reg.add(r.method, "auc", r.value, input="charge1c", dataset="hust", split="hust", N=N, ci_low=r.ci_low,
                    ci_high=r.ci_high, key="charge1c",
                    notes=f"{EXPLOR}; dq_logvar = shape-only part = the drift formula; negated = sign flipped")

    # 4: detection time at alpha = 10 %
    for ds, sp, grid in [("severson", "test", SEV_GRID), ("severson", "validation", SEV_GRID), ("hust", "hust", HUST_GRID)]:
        if ds == "severson":
            m = (L.split == sp).to_numpy()
            cells, life = L.index[m], life_sev[m]
            P = np.column_stack([sev_p(S, L, N, sp)[0] for N in grid])
            y = L.short_rel.to_numpy()[m].astype(bool)
        else:
            cells, life = h["ids"], h["life"]
            P = np.column_stack([hust_p(Sh, h, N)[0] for N in grid])
            y = h["y"].astype(bool)
        fired = P <= 0.10
        first = np.array([grid[np.argmax(f)] if f.any() else np.nan for f in fired])
        frac = first / life
        for i, c in enumerate(cells):
            if y[i]:
                det.add("pca_drift", "first_alarm_N", first[i], dataset=ds, split=sp, key=str(c),
                        notes=f"lifetime {int(life[i])}; alpha = 0.10; grid {grid[0]}..{grid[-1]} step 10")
                det.add("pca_drift", "first_alarm_frac_life", frac[i], dataset=ds, split=sp, key=str(c))
        fy = frac[y & np.isfinite(frac)]
        q1, med, q3 = (np.percentile(fy, [25, 50, 75]) if len(fy) else (np.nan,) * 3)
        tag = EXPLOR if ds == "hust" else ""
        for metric, v in [("n_short", int(y.sum())), ("n_detected", int(np.isfinite(first[y]).sum())),
                          ("median_frac_life", med), ("q1_frac_life", q1), ("q3_frac_life", q3),
                          ("median_first_N", np.nanmedian(first[y]) if np.isfinite(first[y]).any() else np.nan),
                          ("median_life_short", float(np.median(life[y]))),
                          ("normal_ever_alarmed_pct", 100 * fired[~y].any(axis=1).mean())]:
            det.add("pca_drift", metric, v, dataset=ds, split=sp, key="summary",
                    notes=f"alpha = 0.10; first N on the grid {grid[0]}..{grid[-1]} (step 10) at which p <= alpha; {tag}")
    reg.save()
    det.save()
    df = reg.frame()
    t = df[df.metric.isin(["alarm_hits", "alarm_n_short", "alarm_false", "alarm_n_normal"])]
    print(t.pivot_table(index=["dataset", "split", "N"], columns=["key", "metric"], values="value").astype(int).to_string())
    print(df[df.metric.isin(["n_calibration_min", "n_calibration_max", "p_resolution"])].pivot_table(
        index=["dataset", "split", "N"], columns="metric", values="value").round(3).to_string())
    print(df[(df.metric == "auc")].pivot_table(index="method", columns="N", values="value").round(2).to_string())
    d = det.frame()
    print(d[d.key == "summary"].pivot_table(index=["dataset", "split"], columns="metric", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
