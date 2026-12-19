"""E1 (R17): the batch confound, method by method.

For every Table-1 method and N in {10, 20, 40, 60, 100}, on the Severson TEST set:
  auc_pooled_550         original metric: AUC for 'lifetime < 550 cycles', pooled over all test cells
  auc_batch2_membership  AUC of the same score for 'cell is in batch 2'
  auc_batchsafe          Eq. 2 (batch-safe label, q = 0.25)
each with a 95% interval (2,000 within-batch resamples, seed 2027, all metrics on the same resamples).
Also on the VALIDATION set: within-batch rho (Eq. 3) and batch-safe AUC.
A pure 'is batch 2' indicator is added as a reference row.

'Best time-series model' = Holt smoothing on capacity, the row shown in v2 Table 1 (it was picked there
by test-set AUC; E8 re-tunes the time-series models on training cells only).
Our model is undefined at N = 10 (the drift is measured from cycle 10), so that cell is NaN.

Run:  python revision/e01_confound.py      Output: results/revision/E1_confound.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import ts_models as src_ts  # noqa: E402

METHODS = ["pca_drift", "dq_logvar", "capacity_slope", "isolation_forest", "lof", "mahalanobis",
           "logreg_SUPERVISED", "holt[cap]"]
NS = [10, 20, 40, 60, 100]
INPUT = {"pca_drift": "dQ curve, 200 pts", "dq_logvar": "dQ curve, 1000 pts", "capacity_slope": "capacity series",
         "isolation_forest": "15 features", "lof": "15 features", "mahalanobis": "15 features",
         "logreg_SUPERVISED": "15 features", "holt[cap]": "capacity series", "batch2_indicator": "batch id"}


def holt_cap_n10():
    """Holt smoothing on the capacity-loss series, cycles 2..10 (not computed by src/ts_models.py)."""
    Q, cid, _ = common.sev_q200()
    cap_loss, first = src_ts.build_series(Q)["cap"]
    X = cap_loss[:, first - 1:10]
    return pd.Series(src_ts.per_cell(src_ts._holt, X), index=cid)


def main():
    S = common.sev_v2_scores()
    S[10]["holt[cap]"] = holt_cap_n10()
    L = stats.labels().set_index("cell_id")
    reg = Registry("E1_confound")
    for split in ["test", "validation"]:
        d = L[L.split == split]
        ids, y, b, life = d.index, d.short_rel.to_numpy(), d.batch.to_numpy(), d.cycle_life.to_numpy()
        for N in NS:
            sc = {m: S[N][m].loc[ids].to_numpy() for m in METHODS if m in S[N]}
            sc["batch2_indicator"] = (b == 2).astype(float)
            for m in sc:
                if not np.isfinite(sc[m]).all():
                    raise ValueError(f"non-finite scores {m} N={N}")
            res = stats.joint_bootstrap(sc, y, b)
            for _, r in res.iterrows():
                reg.add(r.method, "auc_batchsafe", r.value, input=INPUT[r.method], split=split, N=N,
                        ci_low=r.ci_low, ci_high=r.ci_high, notes="Eq. 2, q = 0.25")
                reg.add(r.method, "rho_within", stats.rho_within(sc[r.method], life, b), input=INPUT[r.method],
                        split=split, N=N, notes="Eq. 3")
            if split == "test":
                y550 = (life < 550).astype(int)
                pooled = stats.joint_bootstrap(sc, y550, b, metric=stats.auc_pooled)
                member = stats.joint_bootstrap(sc, (b == 2).astype(int), b, metric=stats.auc_pooled)
                for name, res_, note in [("auc_pooled_550", pooled, "original metric: life < 550, all test cells pooled"),
                                         ("auc_batch2_membership", member, "AUC of the score for 'cell is in batch 2'")]:
                    for _, r in res_.iterrows():
                        reg.add(r.method, name, r.value, input=INPUT[r.method], split=split, N=N,
                                ci_low=r.ci_low, ci_high=r.ci_high, notes=note)
        metrics = ["auc_batchsafe", "rho_within"] + (["auc_pooled_550", "auc_batch2_membership"] if split == "test" else [])
        for metric in metrics:
            reg.add("pca_drift", metric, np.nan, input=INPUT["pca_drift"], split=split, N=10,
                    notes="undefined: drift is measured from cycle 10")
    reg.save()
    t = reg.frame()
    t = t[t.split == "test"].pivot_table(index=["method", "N"], columns="metric", values="value")
    print(t[["auc_pooled_550", "auc_batch2_membership", "auc_batchsafe"]].round(2).to_string())


if __name__ == "__main__":
    main()
