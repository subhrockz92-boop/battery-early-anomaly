"""E3 (R15): anomaly detectors on the SAME input as our model.

Detectors (settings as in v2): Isolation Forest (500 trees, random_state = 2027), LOF (k = 10, novelty mode),
Mahalanobis distance with Ledoit-Wolf shrinkage. Higher score = more anomalous = predicted short-lived.
Inputs, all at cycle N, all fitted on the 41 TRAINING cells only:
  dq_curve   the raw 200-point drift dQ_N(V) = Q_N(V) - Q_10(V); each grid point standardised with the
             training cells' mean and standard deviation at that N
  pca_code   the 5-dimensional code z_N = W dQ_N (same W as our model), standardised with training statistics
  15 features (v2 baselines, unchanged; random_state 0) kept as a separate block
Severson: batch-safe AUC (test, validation) at N in {20, 40, 60, 100}, 95% CI (2,000 resamples); paired
bootstrap vs ours (20,000), Holm over all 9 detector comparisons x 4 N within each split.
HUST (exploratory, not pre-registered): same detectors on dq_curve and pca_code with the same 5-fold
cross-fitting as our model (folds seed 0; PCA, scalers and detectors fit on the other 4 folds), N in
{50, 100, 150, 200}; AUC with 95% CI; paired vs ours, Holm over the 6 x 4 comparisons.

Run:  python revision/e03_detectors_dq.py      Output: results/revision/E3_detectors_dq.csv
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import hust_score as H  # noqa: E402

REF, K = 10, 5
NS = [20, 40, 60, 100]
NS_HUST = [50, 100, 150, 200]
EXPLOR = "exploratory (not pre-registered)"
DET = ["isolation_forest", "lof", "mahalanobis"]
INPUTS = {"dq_curve": "dQ curve, 200 pts (standardised per point)", "pca_code": "PCA code z_N (5-dim)",
          "feat15": "15 features"}


def detect(name, Xtr, Xal):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xal)
    if name == "isolation_forest":
        return -IsolationForest(n_estimators=500, random_state=stats.SEED).fit(A).score_samples(B)
    if name == "lof":
        return -LocalOutlierFactor(n_neighbors=10, novelty=True).fit(A).score_samples(B)
    return LedoitWolf().fit(A).mahalanobis(B)


def code(m, inp):
    return m if inp == "feat15" else f"{m}[{inp}]"


def severson(reg):
    S = common.sev_v2_scores()
    Q, cid, _ = common.sev_q200()
    dQ = Q - Q[:, REF - 1:REF, :]
    L = stats.labels().set_index("cell_id").loc[cid]
    train = (L.split == "train").to_numpy()
    W = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_
    scores = {}
    for N in NS:
        x = dQ[:, N - 1, :]
        z = x @ W.T
        s = {"pca_drift": S[N]["pca_drift"].loc[cid].to_numpy()}
        for m in DET:
            s[code(m, "dq_curve")] = detect(m, x[train], x)
            s[code(m, "pca_code")] = detect(m, z[train], z)
            s[code(m, "feat15")] = S[N][m].loc[cid].to_numpy()
        scores[N] = s
    rows = []
    for split in ["test", "validation"]:
        msk = (L.split == split).to_numpy()
        y, b = L.short_rel.to_numpy()[msk], L.batch.to_numpy()[msk]
        for N in NS:
            res = stats.joint_bootstrap({k: v[msk] for k, v in scores[N].items()}, y, b, ref="pca_drift")
            for _, r in res.iterrows():
                inp = "dq" if r.method == "pca_drift" else (r.method.split("[")[1][:-1] if "[" in r.method else "feat15")
                reg.add(r.method, "auc_batchsafe", r.value, input=INPUTS.get(inp, "dQ curve, 200 pts"), split=split,
                        N=N, ci_low=r.ci_low, ci_high=r.ci_high, notes="Eq. 2, q = 0.25; detectors fit on training cells")
                if r.method != "pca_drift":
                    rows.append((r.method, INPUTS[inp], split, N, r.delta, r.delta_low, r.delta_high, r.p))
    for split in ["test", "validation"]:
        fam = [x for x in rows if x[2] == split]
        adj = stats.holm([x[7] for x in fam])
        for (m, inp, sp, N, d, lo, hi, p), q in zip(fam, adj):
            reg.add(m, "delta_auc_vs_ours", d, input=inp, split=sp, N=N, ci_low=lo, ci_high=hi, p_holm=q, p_raw=p,
                    versus="pca_drift", family=f"E3 detectors (9 x 4 N), {sp}",
                    notes="AUC(ours) - AUC(detector); paired bootstrap 20,000 within batch")


def hust(reg):
    h = common.hust_data()
    Qh, y = h["Q"]["charge1c"], h["y"]
    dQ = Qh - Qh[:, REF - 1:REF, :]
    ours = H.all_scores(Qh, h["cap"])
    rows = []
    for N in NS_HUST:
        x = dQ[:, N - 1, :]
        s = {"pca_drift": ours[N]["pca_drift"], "isolation_forest[drift_stats]": ours[N]["isolation_forest"]}
        for m in DET:
            s[code(m, "dq_curve")] = np.full(len(y), np.nan)
            s[code(m, "pca_code")] = np.full(len(y), np.nan)
        for tr, te in h["folds"]:
            W = PCA(n_components=K, random_state=H.SEED).fit(dQ[tr, REF:, :].reshape(-1, dQ.shape[2])).components_
            z = x @ W.T
            for m in DET:
                s[code(m, "dq_curve")][te] = detect(m, x[tr], x[te])
                s[code(m, "pca_code")][te] = detect(m, z[tr], z[te])
        res = stats.joint_bootstrap(s, y, np.ones(len(y)), ref="pca_drift")
        for _, r in res.iterrows():
            inp = r.method.split("[")[1][:-1] if "[" in r.method else "dq"
            note = (f"{EXPLOR}; 5-fold cross-fitting (folds seed 0)" if r.method != "isolation_forest[drift_stats]"
                    else "pre-registered baseline (5 drift statistics), shown for reference; values as in Table 4 / Fig. 4")
            reg.add(r.method, "auc", r.value, input=f"charge1c; {INPUTS.get(inp, inp)}", dataset="hust", split="hust",
                    N=N, ci_low=r.ci_low, ci_high=r.ci_high, key="charge1c", notes=note)
            if r.method not in ("pca_drift", "isolation_forest[drift_stats]"):
                rows.append((r.method, INPUTS[inp], N, r.delta, r.delta_low, r.delta_high, r.p))
    adj = stats.holm([x[6] for x in rows])
    for (m, inp, N, d, lo, hi, p), q in zip(rows, adj):
        reg.add(m, "delta_auc_vs_ours", d, input=f"charge1c; {inp}", dataset="hust", split="hust", N=N, ci_low=lo,
                ci_high=hi, p_holm=q, p_raw=p, versus="pca_drift", key="charge1c",
                family="E3 HUST detectors (6 x 4 N)", notes=f"{EXPLOR}; paired bootstrap 20,000")


def main():
    reg = Registry("E3_detectors_dq")
    severson(reg)
    hust(reg)
    reg.save()
    df = reg.frame()
    for (ds, sp), t in df[df.metric.isin(["auc_batchsafe", "auc"])].groupby(["dataset", "split"]):
        print(f"\n{ds} {sp}: AUC")
        print(t.pivot(index="method", columns="N", values="value").round(2).to_string())
    d = df[df.metric == "delta_auc_vs_ours"]
    print("\nComparisons NOT significant after Holm (p_Holm >= 0.05):")
    print(d[d.p_holm >= 0.05][["method", "split", "N", "value", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
