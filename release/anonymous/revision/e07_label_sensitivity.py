"""E7 (R10): sensitivity to the label definition.

Short-lived = lifetime in the bottom q of the cell's own batch (Eq. 1), q in {0.10, 0.25 (main), 0.33}.
  counts       n+ and n- per batch per split (test batch 1, test batch 2, validation = batch 3, HUST)
  AUCs         batch-safe AUC [95% CI] on test and validation at N in {40, 60, 100}, and the per-batch AUCs
               (test batch 1, test batch 2, validation), so the small batch-1 test subset is visible
  methods      ours, drift formula, the three 15-feature detectors (no 'best' detector is picked, to avoid
               choosing on test results), the four supervised models (logistic regression, trained on the old
               life < 550 label as in v2, and the three Severson elastic nets, trained on log lifetime: none of
               them depends on q), and Holt smoothing on capacity (the v2 Table-1 time-series row)
  HUST         (exploratory) the pre-registered methods at N = 100 under each q (HUST is one batch)
A per-batch AUC is reported only when the batch has at least one cell in each class; CIs need >= 2 per class.

Run:  python revision/e07_label_sensitivity.py      Output: results/revision/E7_label_sensitivity.csv
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import e04_severson_elasticnet as e04  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import hust_score as H  # noqa: E402

QS = [0.10, 0.25, 0.33]
NS = [40, 60, 100]
METHODS = ["pca_drift", "dq_logvar", "isolation_forest", "lof", "mahalanobis", "holt[cap]", "logreg_SUPERVISED",
           "severson_variance", "severson_discharge", "severson_full"]
EXPLOR = "exploratory (not pre-registered)"


def main():
    S = common.sev_v2_scores()
    E4 = e04.model_scores(NS)
    reg = Registry("E7_label_sensitivity")
    h = common.hust_data()
    hs = H.all_scores(h["Q"]["charge1c"], h["cap"])[100]
    for q in QS:
        key = f"q={q:.2f}"
        L = stats.labels(q).set_index("cell_id")
        for (sp, b), g in L[L.split.isin(["train", "test", "validation"])].groupby(["split", "batch"]):
            reg.add("label", "n_pos", int(g.short_rel.sum()), split=sp, key=key, notes=f"batch {b}", family=f"batch {b}")
            reg.add("label", "n_neg", int((1 - g.short_rel).sum()), split=sp, key=key, notes=f"batch {b}", family=f"batch {b}")
        for b, g in L.groupby("batch"):
            reg.add("label", "threshold_cycles", g.loc[g.short_rel == 1, "cycle_life"].max(), key=key,
                    family=f"batch {b}", notes=f"batch {b}: largest lifetime labelled short-lived")
        for split in ["test", "validation"]:
            d = L[L.split == split]
            ids, y, b = d.index, d.short_rel.to_numpy(), d.batch.to_numpy()
            for N in NS:
                sc = {m: (E4[N][m] if m.startswith("severson") else S[N][m]).loc[ids].to_numpy() for m in METHODS}
                res = stats.joint_bootstrap(sc, y, b)
                for _, r in res.iterrows():
                    reg.add(r.method, "auc_batchsafe", r.value, split=split, N=N, ci_low=r.ci_low, ci_high=r.ci_high,
                            key=key, notes="Eq. 2 with this q")
                for bb in np.unique(b):
                    k = b == bb
                    npos = int(y[k].sum())
                    if npos == 0 or npos == k.sum():
                        for m in METHODS:
                            reg.add(m, "auc_batch", np.nan, split=split, N=N, key=key, family=f"batch {bb}",
                                    notes=f"batch {bb}: undefined, n+ = {npos}")
                        continue
                    if min(npos, k.sum() - npos) >= 2:
                        rb = stats.joint_bootstrap({m: v[k] for m, v in sc.items()}, y[k], b[k])
                    else:
                        rb = None
                    for m in METHODS:
                        v = stats.auc_within(y[k], sc[m][k], b[k])
                        lo, hi = (rb.set_index("method").loc[m, ["ci_low", "ci_high"]] if rb is not None else (np.nan, np.nan))
                        reg.add(m, "auc_batch", v, split=split, N=N, ci_low=lo, ci_high=hi, key=key,
                                family=f"batch {bb}", notes=f"batch {bb}: n+ = {npos}, n- = {int(k.sum()) - npos}")
        life = h["life"]
        yq = (life <= np.quantile(life, q)).astype(int)
        reg.add("label", "n_pos", int(yq.sum()), dataset="hust", split="hust", key=key)
        reg.add("label", "n_neg", int((1 - yq).sum()), dataset="hust", split="hust", key=key)
        reg.add("label", "threshold_cycles", float(np.quantile(life, q)), dataset="hust", split="hust", key=key)
        res = stats.joint_bootstrap({m: hs[m] for m in H.METHODS}, yq, np.ones(len(yq)))
        for _, r in res.iterrows():
            reg.add(r.method, "auc", r.value, input="charge1c", dataset="hust", split="hust", N=100, ci_low=r.ci_low,
                    ci_high=r.ci_high, key=key, notes=EXPLOR if q != 0.25 else "q = 0.25 is the pre-registered label")
    reg.save()
    df = reg.frame()
    c = df[df.method == "label"].pivot_table(index=["dataset", "split", "family"], columns=["key", "metric"], values="value")
    print(c.to_string())
    a = df[df.metric == "auc_batchsafe"].pivot_table(index="method", columns=["key", "split", "N"], values="value")
    print(a.loc[METHODS].round(2).to_string())
    pb = df[(df.metric == "auc_batch") & (df.N == 60)].pivot_table(index="method", columns=["key", "split", "family"], values="value")
    print("\nper-batch AUC, N = 60"); print(pb.loc[METHODS].round(2).to_string())
    print(df[(df.dataset == "hust") & (df.metric == "auc")].pivot_table(index="method", columns="key", values="value").round(2))


if __name__ == "__main__":
    main()
