"""E2 (R14): Table 1 with 95% intervals and honest bolding.

Rows: the eight v2 Table-1 methods + Severson et al.'s three elastic-net models (E4, supervised).
Columns: test and validation, N in {20, 40, 60, 100}. Cell: batch-safe AUC [95% CI] (2,000 within-batch
resamples, seed 2027).
Bolding rule: in every column the method with the highest point estimate is bold, whoever it is.
Dagger: every other method whose paired difference from that column's best method is NOT significant
(paired bootstrap, 20,000 within-batch resamples; Holm over all comparisons in the table, i.e. 10 methods
x 8 columns = 80 tests).

Run:  python revision/e02_table1_ci.py      Output: results/revision/E2_table1_ci.csv
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import e04_severson_elasticnet as e04  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

METHODS = ["pca_drift", "dq_logvar", "capacity_slope", "isolation_forest", "lof", "mahalanobis", "holt[cap]",
           "logreg_SUPERVISED", "severson_variance", "severson_discharge", "severson_full"]
NS = [20, 40, 60, 100]
INPUT = {"pca_drift": "dQ curve, 200 pts", "dq_logvar": "dQ curve, 1000 pts", "capacity_slope": "capacity series",
         "isolation_forest": "15 features", "lof": "15 features", "mahalanobis": "15 features",
         "holt[cap]": "capacity series", "logreg_SUPERVISED": "15 features (supervised, label life<550)",
         "severson_variance": "1 Severson feature (supervised)", "severson_discharge": "6 Severson features (supervised)",
         "severson_full": "9 Severson features (supervised)"}


def main():
    S = common.sev_v2_scores()
    E4 = e04.model_scores(NS)
    L = stats.labels().set_index("cell_id")
    reg = Registry("E2_table1_ci")
    comps = []
    for split in ["test", "validation"]:
        d = L[L.split == split]
        ids, y, b = d.index, d.short_rel.to_numpy(), d.batch.to_numpy()
        for N in NS:
            sc = {m: (E4[N][m] if m.startswith("severson") else S[N][m]).loc[ids].to_numpy() for m in METHODS}
            point = {m: stats.auc_within(y, sc[m], b) for m in METHODS}
            best = max(METHODS, key=lambda m: point[m])
            res = stats.joint_bootstrap(sc, y, b, ref=best)
            shown_best = round(point[best], 2)
            for _, r in res.iterrows():
                reg.add(r.method, "auc_batchsafe", r.value, input=INPUT[r.method], split=split, N=N, ci_low=r.ci_low,
                        ci_high=r.ci_high, notes="Eq. 2; 2,000 within-batch resamples, seed 2027")
                reg.add(r.method, "is_column_best", float(round(r.value, 2) == shown_best), input=INPUT[r.method],
                        split=split, N=N, notes=f"bold if equal to the column maximum at two decimals ({best} is the top)")
                if r.method != best:
                    comps.append(dict(method=r.method, split=split, N=N, best=best, d=r.delta, lo=r.delta_low,
                                      hi=r.delta_high, p=r.p))
    adj = stats.holm([c["p"] for c in comps])
    for c, q in zip(comps, adj):
        reg.add(c["method"], "delta_auc_vs_best", c["d"], input=INPUT[c["method"]], split=c["split"], N=c["N"],
                ci_low=c["lo"], ci_high=c["hi"], p_holm=q, p_raw=c["p"], versus=c["best"],
                family="E2 Table 1: every method vs its column's best (10 x 8 columns)",
                notes="AUC(best) - AUC(method); paired bootstrap 20,000 within batch; dagger if p_holm >= 0.05")
    reg.save()
    df = reg.frame()
    a = df[df.metric == "auc_batchsafe"].pivot_table(index="method", columns=["split", "N"], values="value").loc[METHODS]
    dg = df[df.metric == "delta_auc_vs_best"].pivot_table(index="method", columns=["split", "N"], values="p_holm")
    print("batch-safe AUC (B = column best, + = not significantly different from best after Holm)")
    best = df[(df.metric == "is_column_best") & (df.value == 1)]
    for m in METHODS:
        cells = []
        for col in a.columns:
            v = a.loc[m, col]
            isb = ((best.method == m) & (best.split == col[0]) & (best.N == col[1])).any()
            p = dg.loc[m, col] if m in dg.index and col in dg.columns else np.nan
            cells.append(f"{v:.2f}{'B' if isb else ('+' if np.isfinite(p) and p >= 0.05 else ' ')}")
        print(f"{m:20s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
