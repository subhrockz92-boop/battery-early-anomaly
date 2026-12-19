"""E5 (R6): what carries the signal? Is our score just the norm of the drift?

Scores (higher = predicted short-lived), all from the drift x = dQ_N(V) = Q_N(V) - Q_10(V) on the 200-point grid:
  l2_norm        ||x||_2                    log_l2_norm   log10 ||x||_2   (same ranking, so same AUC)
  shift_abs      |mean_V x|                 (uniform shift only, magnitude)
  shift_only     -mean_V x                  (uniform shift only, signed as in v2 Sec. V-F: capacity loss -> higher)
  shape_only     log10 Var_V x              (= the drift formula on the same grid; shape only)
  pc1_abs, pc2_abs     |z_1|, |z_2|         (one PCA component at a time; z = W x)
  pc12_norm      ||(z_1, z_2)||
  pca_drift      ours: log10 ||z||, K = 5
Severson: batch-safe AUC (test, validation), N in {20, 40, 60, 100}; W fit on the training cells.
HUST (exploratory, not pre-registered): 1C charge segment, N in {50, 100, 150, 200}; W from the same 5-fold
cross-fitting as our model (folds seed 0).
95% CI from 2,000 within-batch resamples; paired difference to ours from 20,000; Holm over the
8 scores x 4 N of each split. Also: Spearman(ours, ||x||_2) across cells for every split and N.

Run:  python revision/e05_norm_components.py      Output: results/revision/E5_norm_components.csv
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import hust_score as H  # noqa: E402

REF, K = 10, 5
NS = [20, 40, 60, 100]
NS_HUST = [50, 100, 150, 200]
EXPLOR = "exploratory (not pre-registered)"
DESC = {"l2_norm": "||dQ_N||_2", "log_l2_norm": "log10 ||dQ_N||_2", "shift_abs": "|mean_V dQ_N|",
        "shift_only": "-mean_V dQ_N", "shape_only": "log10 Var_V dQ_N", "pc1_abs": "|z_1|", "pc2_abs": "|z_2|",
        "pc12_norm": "||(z_1, z_2)||", "pca_drift": "log10 ||z||, K = 5 (ours)"}


def scores_from(x, W):
    z = x @ W.T
    l2 = np.linalg.norm(x, axis=1)
    return {"pca_drift": np.log10(np.linalg.norm(z, axis=1) + 1e-12), "l2_norm": l2, "log_l2_norm": np.log10(l2 + 1e-12),
            "shift_abs": np.abs(x.mean(axis=1)), "shift_only": -x.mean(axis=1),
            "shape_only": np.log10(x.var(axis=1) + 1e-12), "pc1_abs": np.abs(z[:, 0]), "pc2_abs": np.abs(z[:, 1]),
            "pc12_norm": np.linalg.norm(z[:, :2], axis=1)}


def record(reg, res, scores, split, N, dataset, note, comps, metric):
    for _, r in res.iterrows():
        reg.add(r.method, metric, r.value, input=DESC[r.method], dataset=dataset, split=split, N=N, ci_low=r.ci_low,
                ci_high=r.ci_high, notes=note, key="charge1c" if dataset == "hust" else "")
        if r.method != "pca_drift":
            comps.append((r.method, dataset, split, N, r.delta, r.delta_low, r.delta_high, r.p))
    reg.add("pca_drift", "spearman_vs_l2norm", spearmanr(scores["pca_drift"], scores["l2_norm"]).correlation,
            input="dQ curve", dataset=dataset, split=split, N=N, notes=note, key="charge1c" if dataset == "hust" else "")


def main():
    reg = Registry("E5_norm_components")
    comps = []
    Q, cid, _ = common.sev_q200()
    dQ = Q - Q[:, REF - 1:REF, :]
    L = stats.labels().set_index("cell_id").loc[cid]
    train = (L.split == "train").to_numpy()
    W = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_
    for N in NS:
        sc = scores_from(dQ[:, N - 1, :], W)
        for split in ["test", "validation"]:
            k = (L.split == split).to_numpy()
            s = {m: v[k] for m, v in sc.items()}
            res = stats.joint_bootstrap(s, L.short_rel.to_numpy()[k], L.batch.to_numpy()[k], ref="pca_drift")
            record(reg, res, s, split, N, "severson", "Eq. 2, q = 0.25", comps, "auc_batchsafe")
    h = common.hust_data()
    Qh, y = h["Q"]["charge1c"], h["y"]
    dQh = Qh - Qh[:, REF - 1:REF, :]
    for N in NS_HUST:
        x = dQh[:, N - 1, :]
        sc = {m: np.full(len(y), np.nan) for m in DESC}
        for tr, te in h["folds"]:
            Wf = PCA(n_components=K, random_state=H.SEED).fit(dQh[tr, REF:, :].reshape(-1, dQh.shape[2])).components_
            for m, v in scores_from(x[te], Wf).items():
                sc[m][te] = v
        ours = H.all_scores(Qh, h["cap"])[N]["pca_drift"] if N == NS_HUST[0] else None
        if ours is not None:
            assert np.allclose(ours, sc["pca_drift"]), "cross-fitted score differs from src/hust_score.py"
        res = stats.joint_bootstrap(sc, y, np.ones(len(y)), ref="pca_drift")
        record(reg, res, sc, "hust", N, "hust", f"{EXPLOR}; 5-fold cross-fitting (folds seed 0)", comps, "auc")
    for (ds, sp) in [("severson", "test"), ("severson", "validation"), ("hust", "hust")]:
        fam = [c for c in comps if c[1] == ds and c[2] == sp]
        for (m, d_, s_, N, d, lo, hi, p), q in zip(fam, stats.holm([c[7] for c in fam])):
            reg.add(m, "delta_auc_vs_ours", d, input=DESC[m], dataset=d_, split=s_, N=N, ci_low=lo, ci_high=hi,
                    p_holm=q, p_raw=p, versus="pca_drift", family=f"E5 scores (8 x 4 N), {s_}",
                    key="charge1c" if d_ == "hust" else "",
                    notes=("" if d_ == "severson" else EXPLOR + "; ") + "AUC(ours) - AUC(score); paired bootstrap 20,000")
    reg.save()
    df = reg.frame()
    for (ds, sp), t in df[df.metric.isin(["auc_batchsafe", "auc"])].groupby(["dataset", "split"]):
        print(f"\n{ds} {sp}")
        print(t.pivot(index="method", columns="N", values="value").round(2).to_string())
    print("\nSpearman(ours, ||dQ||)")
    print(df[df.metric == "spearman_vs_l2norm"].pivot_table(index=["dataset", "split"], columns="N", values="value").round(3).to_string())
    d = df[(df.metric == "delta_auc_vs_ours") & (df.p_holm < 0.05)]
    print("\nSignificant differences to ours (Holm):")
    print(d[["method", "split", "N", "value", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
