"""E12 (R15, R3; fairness, rule 5): do two glitches in the summary capacity series hurt the baselines?

The per-cycle summary discharge capacity QD is 1.54 Ah at b1c0 cycle 12 and 2.88 Ah at b1c18 cycle 40 (both TEST
cells; normal values are about 1.0-1.1 Ah; found in E9, log D18). These values enter
  - the 15 early-cycle features of the v2 baselines (capacity-fade slope / intercept, max capacity minus cycle 2)
    -> capacity fade, Isolation Forest, LOF, Mahalanobis, supervised logistic regression;
  - Severson's discharge model (max minus cycle 2) and full model (slope, intercept).
Here the two values are replaced by the same cell's previous cycle, every feature is recomputed (the uncleaned
recomputation reproduces data/processed/features.csv exactly), every model is refit exactly as before, and the
batch-safe AUC is compared (supplementary; the main rows are NOT replaced). Paired difference cleaned - original
with 20,000 within-batch resamples; Holm over all 8 methods x 4 N of each split.

Run:  python revision/e12_qd_glitch_fairness.py      Output: results/revision/E12_qd_glitch_fairness.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import e04_severson_elasticnet as e04  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import run_baselines as RB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NS = [20, 40, 60, 100]
GLITCHES = [("b1c0", 12), ("b1c18", 40)]
V2 = ["capacity_slope", "isolation_forest", "lof", "mahalanobis", "logreg_SUPERVISED"]
SEV = ["severson_variance", "severson_discharge", "severson_full"]


def v2_features(raw, N):
    """features.py::cell_features, recomputed from the cached cycles 1..100 (column c-1 = cycle c)."""
    Q, QD, IR, CT, TA, TM = raw["Q"], raw["QD"], raw["IR"], raw["chargetime"], raw["Tavg"], raw["Tmax"]
    ref = 2 if N <= 10 else 10
    dq = Q[:, N - 1, :] - Q[:, ref - 1, :]
    from scipy.stats import kurtosis, skew
    rows = []
    cyc = np.arange(2, N + 1)
    for i in range(len(Q)):
        qd, ir = QD[i, 1:N], IR[i, 1:N]
        ok = np.isfinite(qd)
        slope, icpt = np.polyfit(cyc[ok], qd[ok], 1)
        rows.append({"dq_logvar": np.log10(abs(np.var(dq[i])) + 1e-12), "dq_logmin": np.log10(abs(np.min(dq[i])) + 1e-12),
                     "dq_mean": float(np.mean(dq[i])), "dq_skew": float(skew(dq[i])), "dq_kurt": float(kurtosis(dq[i])),
                     "qd_slope": slope, "qd_intercept": icpt, "qd_cycle2": qd[0], "qd_max_minus_c2": np.nanmax(qd) - qd[0],
                     "ir_cycle2": ir[0], "ir_min": np.nanmin(ir), "ir_change": ir[-1] - ir[0],
                     "chargetime_first5": np.nanmean(CT[i, 1:6]), "tavg_mean": np.nanmean(TA[i, 1:N]),
                     "tmax_max": np.nanmax(TM[i, 1:N])})
    return pd.DataFrame(rows, index=raw["cell_ids"])


def v2_scores(F, L):
    tr_ids = L.index[L.split == "train"]
    y550 = (L.loc[tr_ids, "cycle_life"] < 550).astype(int).to_numpy()
    return {m: pd.Series(RB.MODELS[m](F.loc[tr_ids], F, y550), index=F.index) for m in V2}


def sev_scores(raw, L):
    train = (L.split == "train").to_numpy()
    ylog = np.log10(L.cycle_life.to_numpy())
    out = {}
    for N in NS:
        F = e04.features(raw, N)
        out[N] = {m: pd.Series(e04.fit(F, cols, train, ylog)[2], index=F.index) for m, cols in e04.MODELS.items()}
    return out


def main():
    raw = common.sev_raw()
    L = stats.labels().set_index("cell_id").loc[raw["cell_ids"]]
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]
    QDCOLS = ["qd_slope", "qd_intercept", "qd_cycle2", "qd_max_minus_c2"]
    for N in NS:
        mine = v2_features(raw, N)[cols]
        theirs = feats[feats.N == N].set_index("cell_id").loc[mine.index, cols]
        other = [c for c in cols if not c.startswith("dq_")]
        assert np.allclose(mine[other].to_numpy(), theirs[other].to_numpy(), rtol=1e-9, atol=0), f"features differ at N={N}"
    print("Uncleaned recomputation reproduces every non-dQ feature of features.csv exactly (dQ features are taken "
          "from features.csv itself; the glitches do not touch them).")

    def feats_v2(source, N):
        F = feats[feats.N == N].set_index("cell_id").loc[raw["cell_ids"], cols].copy()
        F[QDCOLS] = v2_features(source, N)[QDCOLS].to_numpy()
        return F
    clean = dict(raw)
    clean["QD"] = raw["QD"].copy()
    pos = {c: i for i, c in enumerate(raw["cell_ids"])}
    for c, k in GLITCHES:
        print(f"  {c} cycle {k}: QD {clean['QD'][pos[c], k - 1]:.3f} -> {clean['QD'][pos[c], k - 2]:.3f} Ah")
        clean["QD"][pos[c], k - 1] = clean["QD"][pos[c], k - 2]
    sev_o, sev_c = sev_scores(raw, L), sev_scores(clean, L)
    reg = Registry("E12_qd_glitch_fairness")
    comps = []
    for N in NS:
        o = {**v2_scores(feats_v2(raw, N), L), **sev_o[N]}
        c = {**v2_scores(feats_v2(clean, N), L), **sev_c[N]}
        S = common.sev_v2_scores()
        for m in V2:      # the 'original' rows must be exactly the Table-1 scores
            assert np.allclose(o[m].loc[S[N][m].index], S[N][m]), (m, N)
        for split in ["test", "validation"]:
            d = L[L.split == split]
            y, b = d.short_rel.to_numpy(), d.batch.to_numpy()
            for m in V2 + SEV:
                sc = {"cleaned": c[m].loc[d.index].to_numpy(), "original": o[m].loc[d.index].to_numpy()}
                res = stats.joint_bootstrap(sc, y, b, ref="cleaned").set_index("method")
                for v in ["original", "cleaned"]:
                    reg.add(m, "auc_batchsafe", res.loc[v, "value"], split=split, N=N, ci_low=res.loc[v, "ci_low"],
                            ci_high=res.loc[v, "ci_high"], key=v,
                            notes="QD glitches b1c0 c12, b1c18 c40 replaced by the previous cycle" if v == "cleaned" else "as in Table 1")
                r = res.loc["original"]
                comps.append((m, split, N, r.delta, r.delta_low, r.delta_high, r.p))
    for sp in ["test", "validation"]:
        fam = [x for x in comps if x[1] == sp]
        for (m, s, N, dlt, lo, hi, p), q in zip(fam, stats.holm([x[6] for x in fam])):
            reg.add(m, "delta_auc_cleaned_minus_original", dlt, split=s, N=N, ci_low=lo, ci_high=hi, p_holm=q, p_raw=p,
                    versus="original", family=f"E12 (8 methods x 4 N), {s}", notes="paired bootstrap 20,000 within batch")
    reg.save()
    df = reg.frame()
    a = df[df.metric == "auc_batchsafe"].pivot_table(index=["method", "key"], columns=["split", "N"], values="value")
    print(a.round(2).to_string())
    dd = df[df.metric == "delta_auc_cleaned_minus_original"]
    print("max |change|:", round(dd.value.abs().max(), 3), " significant changes:", int((dd.p_holm < 0.05).sum()))


if __name__ == "__main__":
    main()
