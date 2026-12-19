"""E4 (R3): the three published elastic-net models of Severson et al. (2019), under the batch-safe metric.

Feature definitions were checked against Severson et al. (2019), Supplementary Table 1 (which features
each model uses) and Supplementary Note 1 (formulas; log = log10). With dQ = Q_N(V) - Q_10(V) on the
1000-point Qdlin grid, p = 1000:
  min    log10 |min dQ|                 var   log10 |var dQ|  (1/(p-1), as in SI eq.)
  skew   log10 |skewness dQ|            kurt  log10 |kurtosis dQ|  (non-excess, m4 / m2^2, as in SI eq.)
  q2     discharge capacity, cycle 2    qmax_q2   max_n Q(n) - Q(2), n = 2..N
  slope, intercept   linear fit of discharge capacity vs cycle number, cycles 2..N
  chargetime   mean charge time of cycles 2..6 (SI: (1/5) sum_{i=2}^{6})
  t_integral   integral of temperature over time, cycles 2..N (sum of per-cycle int T dt)
  ir_min       minimum internal resistance, cycles 2..N      ir_diff   IR(N) - IR(2)
Models (SI Table 1):  variance = [var];  discharge = [min, var, skew, kurt, q2, qmax_q2];
                      full = [min, var, slope, intercept, q2, chargetime, t_integral, ir_min, ir_diff]
Severson use N = 100; here N in {20, 40, 60, 100}. Every feature is defined for N >= 11 (dQ needs cycle 10).
Target: log10 cycle life. Features z-scored on the training cells. Elastic net (sklearn ElasticNetCV):
l1_ratio in {0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1}, 100 alphas, 4-fold CV (shuffled, seed 2027) on the
41 TRAINING cells only. Score = -(predicted log10 life), so higher = shorter predicted life.
Evaluation: batch-safe AUC (test, validation) with 95% CI; paired bootstrap vs ours (20,000), Holm over the
3 models x 4 N of each split. Descriptive only: RMSE in cycles (not used for any choice).

Run:  python revision/e04_severson_elasticnet.py      Outputs: results/revision/E4_severson_elasticnet.csv,
      results/revision/E4_severson_features.csv (the features, for the record)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import OUTDIR, Registry  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
NS = [20, 40, 60, 100]
MODELS = {"severson_variance": ["var"],
          "severson_discharge": ["min", "var", "skew", "kurt", "q2", "qmax_q2"],
          "severson_full": ["min", "var", "slope", "intercept", "q2", "chargetime", "t_integral", "ir_min", "ir_diff"]}
L1 = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]


def features(raw, N):
    Q, QD, IR, CT, TI = raw["Q"], raw["QD"], raw["IR"], raw["chargetime"], raw["tint"]
    dq = Q[:, N - 1, :] - Q[:, 9, :]
    cyc = np.arange(2, N + 1)
    slope, icpt = [], []
    for q in QD[:, 1:N]:
        ok = np.isfinite(q)
        a, b = np.polyfit(cyc[ok], q[ok], 1)
        slope.append(a)
        icpt.append(b)
    lg = lambda x: np.log10(np.abs(x) + 1e-12)  # noqa: E731
    return pd.DataFrame({
        "min": lg(dq.min(axis=1)), "var": lg(dq.var(axis=1, ddof=1)), "skew": lg(skew(dq, axis=1)),
        "kurt": lg(kurtosis(dq, axis=1, fisher=False)), "q2": QD[:, 1], "qmax_q2": np.nanmax(QD[:, 1:N], axis=1) - QD[:, 1],
        "slope": slope, "intercept": icpt, "chargetime": np.nanmean(CT[:, 1:6], axis=1),
        "t_integral": np.nansum(TI[:, 1:N], axis=1), "ir_min": np.nanmin(IR[:, 1:N], axis=1),
        "ir_diff": IR[:, N - 1] - IR[:, 1]}, index=raw["cell_ids"])


def fit(F, cols, train, ylog):
    """Elastic net on the training cells (4-fold CV over alpha and l1_ratio); returns (model, scaler, scores)."""
    X = F[cols].to_numpy()
    sc = StandardScaler().fit(X[train])
    cv = KFold(4, shuffle=True, random_state=stats.SEED)
    m = ElasticNetCV(l1_ratio=L1, alphas=100, cv=cv, max_iter=200000).fit(sc.transform(X[train]), ylog[train])
    return m, sc, -m.predict(sc.transform(X))


def model_scores(Ns=NS):
    """{N: {model: pd.Series of scores by cell_id}} for the three Severson models (used by E2 and E7)."""
    raw = common.sev_raw()
    L = stats.labels().set_index("cell_id").loc[raw["cell_ids"]]
    train = (L.split == "train").to_numpy()
    ylog = np.log10(L.cycle_life.to_numpy())
    out = {}
    for N in Ns:
        F = features(raw, N)
        out[N] = {name: pd.Series(fit(F, cols, train, ylog)[2], index=F.index) for name, cols in MODELS.items()}
    return out


def main():
    raw = common.sev_raw()
    S = common.sev_v2_scores()
    L = stats.labels().set_index("cell_id").loc[raw["cell_ids"]]
    train = (L.split == "train").to_numpy()
    ylog = np.log10(L.cycle_life.to_numpy())
    reg = Registry("E4_severson_elasticnet")
    feats_all, rows = [], []
    for N in NS:
        F = features(raw, N)
        assert np.isfinite(F.to_numpy()).all(), f"non-finite feature at N={N}"
        feats_all.append(F.assign(N=N))
        zero_ir = int((raw["IR"][:, 1:N] == 0).sum())
        scores = {"pca_drift": S[N]["pca_drift"].loc[F.index].to_numpy()}
        for name, cols in MODELS.items():
            m, sc, s = fit(F, cols, train, ylog)
            pred = -s
            scores[name] = s
            coef = ", ".join(f"{c}={v:+.3f}" for c, v in zip(cols, m.coef_))
            note = (f"elastic net, alpha={m.alpha_:.4g}, l1_ratio={m.l1_ratio_}, 4-fold CV on training cells (seed 2027); "
                    f"coefficients (z-scored features): {coef}; IR==0 entries in cycles 2..N: {zero_ir}")
            reg.add(name, "elasticnet_alpha", m.alpha_, input=f"{len(cols)} Severson features", split="train", N=N, notes=note)
            reg.add(name, "elasticnet_l1_ratio", m.l1_ratio_, input=f"{len(cols)} Severson features", split="train", N=N)
            reg.add(name, "n_nonzero_coef", int((m.coef_ != 0).sum()), input=f"{len(cols)} Severson features", split="train", N=N)
            for sp in ["train", "test", "validation"]:
                k = (L.split == sp).to_numpy()
                rmse = float(np.sqrt(np.mean((10 ** pred[k] - L.cycle_life.to_numpy()[k]) ** 2)))
                reg.add(name, "rmse_cycles", rmse, input=f"{len(cols)} Severson features", split=sp, N=N,
                        notes="descriptive only; train = in-sample")
        for sp in ["test", "validation"]:
            k = (L.split == sp).to_numpy()
            res = stats.joint_bootstrap({a: v[k] for a, v in scores.items()}, L.short_rel.to_numpy()[k],
                                        L.batch.to_numpy()[k], ref="pca_drift")
            for _, r in res.iterrows():
                inp = "dQ curve, 200 pts" if r.method == "pca_drift" else f"{len(MODELS[r.method])} Severson features"
                reg.add(r.method, "auc_batchsafe", r.value, input=inp, split=sp, N=N, ci_low=r.ci_low, ci_high=r.ci_high,
                        notes="supervised (trained on lifetimes of the 41 training cells)" if r.method != "pca_drift" else "")
                reg.add(r.method, "rho_within", stats.rho_within(scores[r.method][k], L.cycle_life.to_numpy()[k],
                                                                 L.batch.to_numpy()[k]), input=inp, split=sp, N=N)
                if r.method != "pca_drift":
                    rows.append((r.method, inp, sp, N, r.delta, r.delta_low, r.delta_high, r.p))
    for sp in ["test", "validation"]:
        fam = [x for x in rows if x[2] == sp]
        for (m, inp, s, N, d, lo, hi, p), q in zip(fam, stats.holm([x[7] for x in fam])):
            reg.add(m, "delta_auc_vs_ours", d, input=inp, split=s, N=N, ci_low=lo, ci_high=hi, p_holm=q, p_raw=p,
                    versus="pca_drift", family=f"E4 Severson models (3 x 4 N), {s}",
                    notes="AUC(ours) - AUC(model); paired bootstrap 20,000 within batch")
    reg.save()
    pd.concat(feats_all).rename_axis("cell_id").reset_index().to_csv(OUTDIR / "E4_severson_features.csv", index=False)
    df = reg.frame()
    for metric in ["auc_batchsafe", "rmse_cycles"]:
        print(f"\n{metric}")
        print(df[df.metric == metric].pivot_table(index="method", columns=["split", "N"], values="value").round(2).to_string())
    d = df[df.metric == "delta_auc_vs_ours"]
    print("\nAUC(ours) - AUC(model), p_Holm"); print(d[["method", "split", "N", "value", "p_holm"]].round(3).to_string(index=False))
    print(df[df.metric.isin(["elasticnet_alpha", "elasticnet_l1_ratio", "n_nonzero_coef"])].pivot_table(
        index=["method", "N"], columns="metric", values="value").to_string())


if __name__ == "__main__":
    main()
