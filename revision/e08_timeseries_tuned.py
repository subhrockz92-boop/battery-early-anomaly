"""E8 (R16): time-series baselines tuned on the training cells with the same small budget.

Input series exactly as in src/ts_models.py (up = worse): capacity loss since cycle 2 (cycles 2..N) and drift size
log10 Var_V(Q_k - Q_10) (cycles 11..N). N in {20, 40, 60, 100}.
Each model gets at most 20 configurations (the v2 setting is always one of them). For every model, input and N
the configuration with the highest batch-safe AUC (label q = 0.25) under 5-fold cross-validation on the 41
TRAINING cells only is chosen (folds stratified on batch x label, seed 2027; ties -> earlier configuration in
the grid). Per-cell models (ARIMA, Holt, Kalman, CUSUM) learn nothing across cells, so their CV AUC is simply
their AUC on the training cells. Population models are fit on 4 folds and score the 5th:
  ARIMA   (p,d,q) in {(1,1,0), (0,1,1), (1,1,1), (2,1,0)} x fit fraction {0.5, 0.6, 0.7}  (12; v2 = (1,1,0), 0.6)
  Holt    alpha in {0.1, 0.3, 0.5} x beta in {0.05, 0.1, 0.3}, plus both estimated (v2)    (10)
  Kalman  local linear trend, own filter: level / slope noise ratios (to the cell's measurement noise)
          in {1e-3, 1e-2, 1e-1, 1} x {1e-3, 1e-2, 1e-1, 1}, plus maximum-likelihood variances (v2)  (17)
  CUSUM   reference window {first 25 %, first 10 cycles, first 20 cycles} x allowance k in {0.25, 0.5, 1, 2}
          (12; v2 = first 25 %, k = 0.5). A window is capped at (series length - 2) when the series is shorter.
  DTW     band {5, 10, 20 %} x k-NN {1, 3, 5, 10}                                            (12; v2 = 10 %, 5)
  LSTM-AE hidden {16, 32, 64} x epochs {50, 100}, early stopping on 20 % of the fitting cells, plus v2
          (hidden 16, 300 epochs, no early stopping)                                         (7)
  ROCKET  {1,000, 2,000, 5,000} kernels, ridge alpha by internal CV (supervised)             (3; v2 = 2,000)
All new random steps use seed 2027 (v2 scores keep their own seeds and come from the cached v2 run).
Evaluation: batch-safe AUC [95% CI] on test and validation; paired bootstrap vs ours (20,000), Holm over the
14 model-input pairs x 4 N of each split -- separately for the tuned and for the v2 settings.

Run:  python revision/e08_timeseries_tuned.py
Outputs: results/revision/E8_timeseries_tuned.csv, results/revision/E8_chosen_configs.json
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import OUTDIR, Registry  # noqa: E402

import ts_models as T  # noqa: E402

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
NS = [20, 40, 60, 100]
INPUTS = ["cap", "drift"]
SEED = stats.SEED


# ------------------------------------------------------------------ per-cell models
def arima(x, order, frac):
    from statsmodels.tsa.arima.model import ARIMA
    m = max(6, int(np.ceil(frac * len(x))))
    if len(x) - m < 2:
        return np.nan
    fit = ARIMA(x[:m], order=order, trend="t").fit()
    fc = fit.forecast(len(x) - m)
    sigma = np.sqrt(max(fit.params[-1], 1e-24))
    return float(np.mean(x[m:] - fc) / sigma)


def holt(x, a, b):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    model = ExponentialSmoothing(x, trend="add", initialization_method="estimated")
    fit = model.fit() if a is None else model.fit(smoothing_level=a, smoothing_trend=b)
    return float(fit.trend[-1])


def noise(x):
    return np.median(np.abs(np.diff(x))) / 0.6745 / np.sqrt(2) + 1e-12


def kalman_fixed(X, r_level, r_slope):
    """Local-linear-trend Kalman filter, vectorised over cells. Measurement variance = the cell's noise level^2;
    level / slope process variances = ratio x that. Score = filtered slope at N / its standard error."""
    n, L = X.shape
    s2 = np.array([noise(x) for x in X]) ** 2
    a = np.stack([X[:, 0], np.zeros(n)], axis=1)
    P = np.zeros((n, 2, 2))
    P[:, 0, 0] = P[:, 1, 1] = 1e6 * s2
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Qm = np.zeros((n, 2, 2))
    Qm[:, 0, 0], Qm[:, 1, 1] = r_level * s2, r_slope * s2
    for t in range(L):
        if t > 0:
            a = a @ F.T
            P = F @ P @ F.T + Qm
        S = P[:, 0, 0] + s2
        Kg = P[:, :, 0] / S[:, None]
        a = a + Kg * (X[:, t] - a[:, 0])[:, None]
        P = P - Kg[:, :, None] * P[:, 0, :][:, None, :]
    return a[:, 1] / np.sqrt(np.maximum(P[:, 1, 1], 1e-24))


def cusum(x, window, k):
    L = len(x)
    b = {"q25": max(4, L // 4), "c10": 10, "c20": 20}[window]
    b = min(b, L - 2)
    sigma = noise(x)
    z = (x[b:] - x[:b].mean()) / sigma
    s = best = 0.0
    for v in z:
        s = max(0.0, s + v - k)
        best = max(best, s)
    return best


def cell_scores(model, X, c):
    """Per-cell model with configuration c; a failed fit gets the median score of the same set (as in v2)."""
    if model == "arima":
        s = per_cell(arima, X, c["order"], c["frac"])
    elif model == "holt":
        s = per_cell(holt, X, c["a"], c["b"])
    elif model == "kalman":
        s = per_cell(T._kalman, X) if c["r_level"] is None else kalman_fixed(X, c["r_level"], c["r_slope"])
    else:
        s = np.array([cusum(row, c["window"], c["k"]) for row in X])
    return np.where(np.isfinite(s), s, np.nanmedian(s))


def safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return np.nan


def per_cell(fn, X, *args):
    return np.array(Parallel(n_jobs=-1)(delayed(safe)(fn, row, *args) for row in X))


# ------------------------------------------------------------------ population models
def lstm_scores(X, fit_idx, score_idx, hidden, epochs, early_stop):
    import torch
    from torch import nn
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = np.random.default_rng(SEED)
    fit_idx = np.asarray(fit_idx)
    if early_stop:
        perm = rng.permutation(fit_idx)
        n_val = max(2, int(round(0.2 * len(fit_idx))))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        tr_idx, val_idx = fit_idx, None
    mu, sd = X[tr_idx].mean(), X[tr_idx].std() + 1e-12
    x = torch.tensor((X - mu) / sd, dtype=torch.float32).unsqueeze(-1)

    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(1, hidden, batch_first=True)
            self.dec = nn.LSTM(hidden, hidden, batch_first=True)
            self.out = nn.Linear(hidden, 1)

        def forward(self, s):
            _, (h, _) = self.enc(s)
            y, _ = self.dec(h[-1].unsqueeze(1).repeat(1, s.shape[1], 1))
            return self.out(y)

    model = AE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xt = x[torch.from_numpy(tr_idx)]
    xv = x[torch.from_numpy(val_idx)] if val_idx is not None else None
    best, best_state, patience = np.inf, None, 0
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(xt) - xt) ** 2).mean()
        loss.backward()
        opt.step()
        if xv is not None:
            with torch.no_grad():
                v = float(((model(xv) - xv) ** 2).mean())
            if v < best - 1e-6:
                best, patience = v, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 10:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    with torch.no_grad():
        xs = x[torch.from_numpy(np.asarray(score_idx))]
        return ((model(xs) - xs) ** 2).mean(dim=(1, 2)).numpy()


_KERNELS = {}


def rocket_features(X, n_kernels):
    key = (X.shape[1], n_kernels)
    if key not in _KERNELS:
        _KERNELS[key] = T.make_kernels(X.shape[1], n_kernels, np.random.default_rng(SEED))
    return T.rocket_features(X, _KERNELS[key])


def rocket_scores(X, fit_idx, score_idx, y_all, n_kernels, scale_idx):
    Xs = (X - X[scale_idx].mean()) / (X[scale_idx].std() + 1e-12)
    Fm = rocket_features(Xs, n_kernels)
    sc = StandardScaler().fit(Fm[fit_idx])
    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), class_weight="balanced").fit(sc.transform(Fm[fit_idx]), y_all[fit_idx])
    return clf.decision_function(sc.transform(Fm[score_idx]))


# ------------------------------------------------------------------ grids
def grids():
    g = {"arima": [dict(order=o, frac=f) for o in [(1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 0)] for f in [0.5, 0.6, 0.7]],
         "holt": [dict(a=None, b=None)] + [dict(a=a, b=b) for a in [0.1, 0.3, 0.5] for b in [0.05, 0.1, 0.3]],
         "kalman": [dict(r_level=None, r_slope=None)] + [dict(r_level=r1, r_slope=r2) for r1 in [1e-3, 1e-2, 1e-1, 1]
                                                         for r2 in [1e-3, 1e-2, 1e-1, 1]],
         "cusum": [dict(window=w, k=k) for w in ["q25", "c10", "c20"] for k in [0.25, 0.5, 1.0, 2.0]],
         "dtw_knn": [dict(band=b, k=k) for b in [0.05, 0.10, 0.20] for k in [1, 3, 5, 10]],
         "lstm_ae": [dict(hidden=16, epochs=300, early_stop=False)] + [dict(hidden=h, epochs=e, early_stop=True)
                                                                       for h in [16, 32, 64] for e in [50, 100]],
         "rocket_SUPERVISED": [dict(n_kernels=n) for n in [1000, 2000, 5000]]}
    # put the v2 setting first so that ties resolve to it
    v2 = {"arima": dict(order=(1, 1, 0), frac=0.6), "cusum": dict(window="q25", k=0.5), "dtw_knn": dict(band=0.10, k=5),
          "rocket_SUPERVISED": dict(n_kernels=2000)}
    for m, c in v2.items():
        g[m].remove(c)
        g[m].insert(0, c)
    assert all(len(v) <= 20 for v in g.values())
    return g


def label(c):
    return ", ".join(f"{k}={v}" for k, v in c.items())


def main():
    t0 = time.time()
    Q, cid, _ = common.sev_q200()
    L = stats.labels().set_index("cell_id").loc[cid]
    split = L.split.to_numpy()
    tr = np.flatnonzero(split == "train")
    y = L.short_rel.to_numpy()
    batch = L.batch.to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, batch[tr] * 2 + y[tr]))
    series = T.build_series(Q)
    G = grids()
    S = common.sev_v2_scores()
    reg = Registry("E8_timeseries_tuned")
    chosen, tuned = {}, {N: {} for N in NS}
    for N in NS:
        for inp in INPUTS:
            X = T.window(series[inp], N)
            for model, grid in G.items():
                name = f"{model}[{inp}]"
                cv = []
                final = []
                for ci_, c in enumerate(grid):
                    if model in ("arima", "holt", "kalman", "cusum"):
                        oof = cell_scores(model, X[tr], c)          # selection uses the training cells only
                        final.append(None)
                    else:
                        oof = np.full(len(tr), np.nan)
                        D = (T.dtw_to(X, X[tr], max(2, int(round(c["band"] * X.shape[1])))) if model == "dtw_knn" else None)
                        for f_tr, f_te in folds:
                            fi, si = tr[f_tr], tr[f_te]
                            if model == "dtw_knn":
                                Dsub = D[np.ix_(si, f_tr)].copy()
                                oof[f_te] = np.sort(Dsub, axis=1)[:, :c["k"]].mean(axis=1)
                            elif model == "lstm_ae":
                                oof[f_te] = lstm_scores(X, fi, si, c["hidden"], c["epochs"], c["early_stop"])
                            else:
                                oof[f_te] = rocket_scores(X, fi, si, y, c["n_kernels"], fi)
                        final.append(D)
                    a = stats.auc_within(y[tr], oof, batch[tr])
                    cv.append(a)
                    reg.add(name, "cv_auc_batchsafe", a, input=inp, split="train", N=N, key=label(c),
                            notes=f"5-fold CV on training cells (seed {SEED}); config {ci_ + 1}/{len(grid)}"
                            + ("; v2 setting" if ci_ == 0 else ""))      # the v2 setting is first in every grid
                j = int(np.nanargmax(cv))
                c = grid[j]
                chosen[f"{name} N={N}"] = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
                                           "cv_auc": cv[j], "index_in_grid": j, "grid_size": len(grid),
                                           "is_v2_setting": j == 0}
                if model in ("arima", "holt", "kalman", "cusum"):
                    rest = np.flatnonzero(split != "train")
                    s = np.full(len(cid), np.nan)
                    s[rest] = cell_scores(model, X[rest], c)
                elif model == "dtw_knn":          # test / validation cells vs all 41 training cells
                    rest = np.flatnonzero(split != "train")
                    s = np.full(len(cid), np.nan)
                    s[rest] = np.sort(final[j][rest], axis=1)[:, :c["k"]].mean(axis=1)
                elif model == "lstm_ae":
                    rest = np.flatnonzero(split != "train")
                    s = np.full(len(cid), np.nan)
                    s[rest] = lstm_scores(X, tr, rest, c["hidden"], c["epochs"], c["early_stop"])
                else:
                    rest = np.flatnonzero(split != "train")
                    s = np.full(len(cid), np.nan)
                    s[rest] = rocket_scores(X, tr, rest, y, c["n_kernels"], tr)
                tuned[N][name] = s
                print(f"  N={N:3d} {name:26s} chose [{label(c)}] cv AUC {cv[j]:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    # ---- evaluation
    for setting, src in [("tuned", tuned), ("v2", None)]:
        comps = []
        for sp in ["test", "validation"]:
            k = split == sp
            for N in NS:
                sc = {"pca_drift": S[N]["pca_drift"].loc[cid].to_numpy()[k]}
                for m in T.TS_MODELS:
                    for inp in INPUTS:
                        name = f"{m}[{inp}]"
                        sc[name] = (src[N][name][k] if src is not None else S[N][name].loc[cid].to_numpy()[k])
                res = stats.joint_bootstrap(sc, y[k], batch[k], ref="pca_drift")
                for _, r in res.iterrows():
                    if r.method == "pca_drift" and setting == "v2":
                        continue
                    reg.add(r.method, "auc_batchsafe", r.value, input=r.method.split("[")[1][:-1] if "[" in r.method else "dQ curve",
                            split=sp, N=N, ci_low=r.ci_low, ci_high=r.ci_high, key="" if r.method == "pca_drift" else setting,
                            notes=("settings tuned on training cells by 5-fold CV" if setting == "tuned" else "v2 settings")
                            if r.method != "pca_drift" else "ours")
                    if r.method != "pca_drift":
                        comps.append((r.method, sp, N, r.delta, r.delta_low, r.delta_high, r.p))
                    reg.add(r.method, "rho_within", stats.rho_within(sc[r.method], L.cycle_life.to_numpy()[k], batch[k]),
                            split=sp, N=N, key="" if r.method == "pca_drift" else setting)
        for sp in ["test", "validation"]:
            fam = [c for c in comps if c[1] == sp]
            for (m, s_, N, d, lo, hi, p), q in zip(fam, stats.holm([c[6] for c in fam])):
                reg.add(m, "delta_auc_vs_ours", d, split=s_, N=N, ci_low=lo, ci_high=hi, p_holm=q, p_raw=p,
                        versus="pca_drift", key=setting, family=f"E8 {setting} time-series (14 x 4 N), {s_}",
                        notes="AUC(ours) - AUC(model); paired bootstrap 20,000 within batch")
    reg.save()
    (OUTDIR / "E8_chosen_configs.json").write_text(json.dumps(chosen, indent=1))
    df = reg.frame()
    a = df[df.metric == "auc_batchsafe"].pivot_table(index=["method"], columns=["key", "split", "N"], values="value")
    print(a.round(2).to_string())
    print(f"[E8 total {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
