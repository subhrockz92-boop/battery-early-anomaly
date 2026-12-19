"""Step 20: our trained model against STANDARD TIME-SERIES models.

Every cell gives one value per cycle, so its first N cycles form a time series. Here we run the
standard time-series models on those series and compare them with our PCA drift detector
(pca_drift, Step 11) using the same batch-safe AUC and the same paired bootstrap as Step 14.

Two input series per cell (both oriented so that UP = WORSE):
  cap     capacity loss since cycle 2:   x_k = Q_2(2.0 V) - Q_k(2.0 V),   cycles 2..N
          (the series every battery-prognostics paper uses)
  drift   drift size:   x_k = log10 Var_V(Q_k(V) - Q_10(V)),              cycles 11..N
          (the same information our model uses, so the comparison is fair to the rivals)

Time-series models (one score per cell, higher = more likely to die early):
  arima          FORECASTING. ARIMA(1,1,0) with drift, fitted on the first 60% of the cell's own
                 series, forecasts the rest; score = mean forecast error / residual std
                 ("how much worse than its own forecast").
  holt           EXPONENTIAL SMOOTHING (Holt, additive trend); score = smoothed trend at cycle N
                 (current degradation rate).
  kalman         STATE SPACE. Kalman filter with a local-linear-trend model (noise variances by
                 maximum likelihood); score = filtered slope at N / its standard error.
  cusum          CHANGE DETECTION. Page's CUSUM against the cell's own first quarter of cycles;
                 score = largest CUSUM statistic.
  dtw_knn        DISTANCE. Dynamic time warping (10% band) to the 41 training cells; score = mean
                 distance to the 5 nearest (unusual trajectory = far from everyone).
  lstm_ae        DEEP RECONSTRUCTION. LSTM autoencoder trained on the training cells' series;
                 score = reconstruction error. Needs PyTorch; skipped if it is not installed.
  rocket_SUPERVISED  TIME-SERIES CLASSIFICATION reference. ROCKET (2,000 random convolution
                 kernels) + ridge classifier trained WITH labels (batch-relative short label) on
                 the training cells, like pca_lr_SUPERVISED in Step 12.

All fitted models (dtw_knn, lstm_ae, rocket) use training cells only; test cells contribute only
cycles <= N. Labels are used only for rocket_SUPERVISED and for evaluation.

Run from the project root (after make_curves.py; takes a few minutes, the slowest part is fitting
ARIMA and the Kalman filter for every cell):
    python src/ts_models.py
Optional, for the LSTM:  pip install torch --index-url https://download.pytorch.org/whl/cpu
Outputs:
    results/ts_models.csv           batch-safe AUC and within-batch rank correlation of every model
    results/comparisons_ts.csv      paired tests: AUC(pca_drift) - AUC(time-series model)
    results/ts_auc_vs_n.png         AUC vs N for every model
    results/pca_drift_vs_ts.png     forest plot (N = 40 and 60), like slide 11
"""
import os
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents

from compare import auc_within, holm, paired_test
from evaluate import load_labels
from trajectory import CURVES

warnings.filterwarnings("ignore")              # statsmodels convergence chatter (after importing it)
os.environ["PYTHONWARNINGS"] = "ignore"         # ... also in the parallel worker processes

ROOT = Path(__file__).resolve().parents[1]
OUT_AUC = ROOT / "results" / "ts_models.csv"
OUT_CMP = ROOT / "results" / "comparisons_ts.csv"
FIG_AUC = ROOT / "results" / "ts_auc_vs_n.png"
FIG_CMP = ROOT / "results" / "pca_drift_vs_ts.png"

NS = [20, 40, 60, 100]
REF, K = 10, 5
INPUTS = ["cap", "drift"]
TS_MODELS = ["arima", "holt", "kalman", "cusum", "dtw_knn", "lstm_ae", "rocket_SUPERVISED"]
OURS = "pca_drift"
SPLITS = {"test": "Test set", "secondary_test": "Batch 3"}
SEED = 0


# ------------------------------------------------------------------ input series
def build_series(Q):
    """cap and drift series for every cell and cycle (column k-1 = cycle k), up = worse."""
    cap = np.nanmax(Q, axis=2)                       # discharge capacity of each cycle
    cap_loss = cap[:, 1:2] - cap                     # loss since cycle 2
    dQ = Q - Q[:, REF - 1:REF, :]
    drift = np.log10(dQ.var(axis=2) + 1e-12)
    return {"cap": (cap_loss, 2), "drift": (drift, REF + 1)}   # (values, first usable cycle)


def window(series, N):
    values, first = series
    return values[:, first - 1:N]                    # cycles first..N


# ------------------------------------------------------------------ per-cell models
def _arima(x):
    m = max(6, int(np.ceil(0.6 * len(x))))
    if len(x) - m < 2:
        return np.nan
    fit = ARIMA(x[:m], order=(1, 1, 0), trend="t").fit()
    fc = fit.forecast(len(x) - m)
    sigma = np.sqrt(max(fit.params[-1], 1e-24))     # last parameter = innovation variance
    return float(np.mean(x[m:] - fc) / sigma)


def _holt(x):
    fit = ExponentialSmoothing(x, trend="add", initialization_method="estimated").fit()
    return float(fit.trend[-1])


def _kalman(x):
    fit = UnobservedComponents(x, level="local linear trend").fit(disp=False)
    slope = fit.filtered_state[1, -1]
    se = np.sqrt(max(fit.filtered_state_cov[1, 1, -1], 1e-24))
    return float(slope / se)


def _cusum(x, kappa=0.5):
    b = max(4, len(x) // 4)
    base = x[:b]
    sigma = np.median(np.abs(np.diff(x))) / 0.6745 / np.sqrt(2) + 1e-12   # noise level
    z = (x[b:] - base.mean()) / sigma
    s, best = 0.0, 0.0
    for v in z:
        s = max(0.0, s + v - kappa)
        best = max(best, s)
    return best


def _safe(fn, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fn(x)
        except Exception:
            return np.nan


def per_cell(fn, X):
    return np.array(Parallel(n_jobs=-1)(delayed(_safe)(fn, row) for row in X))


# ------------------------------------------------------------------ population models
def dtw_to(X, R, band):
    """DTW distance from every row of X to every row of R (same length), Sakoe-Chiba band."""
    n, m, L = len(X), len(R), X.shape[1]
    a = np.repeat(X, m, axis=0)
    b = np.tile(R, (n, 1))
    prev = np.full((len(a), L + 1), np.inf)
    prev[:, 0] = 0.0
    for i in range(1, L + 1):
        cur = np.full((len(a), L + 1), np.inf)
        for j in range(max(1, i - band), min(L, i + band) + 1):
            cost = np.abs(a[:, i - 1] - b[:, j - 1])
            cur[:, j] = cost + np.minimum(np.minimum(prev[:, j], cur[:, j - 1]), prev[:, j - 1])
        prev = cur
    return prev[:, L].reshape(n, m)


def dtw_knn(X, train, k=5):
    band = max(2, int(round(0.1 * X.shape[1])))
    D = dtw_to(X, X[train], band)
    tr_idx = np.flatnonzero(train)
    for col, i in enumerate(tr_idx):                 # a training cell is not its own neighbour
        D[i, col] = np.inf
    return np.sort(D, axis=1)[:, :k].mean(axis=1)


def rocket_features(X, kernels):
    n, L = X.shape
    feats = []
    for w, bias, d, pad in kernels:
        span = (len(w) - 1) * d
        Xp = np.pad(X, ((0, 0), (pad, pad))) if pad else X
        out_len = Xp.shape[1] - span
        if out_len < 1:
            feats += [np.zeros(n), np.zeros(n)]
            continue
        conv = sum(w[t] * Xp[:, t * d:t * d + out_len] for t in range(len(w))) + bias
        feats += [(conv > 0).mean(axis=1), conv.max(axis=1)]
    return np.column_stack(feats)


def make_kernels(L, n_kernels, rng):
    kernels = []
    for _ in range(n_kernels):
        length = rng.choice([7, 9, 11])
        w = rng.normal(0, 1, length)
        w -= w.mean()
        max_exp = np.log2(max(1.0, (L - 1) / (length - 1)))
        d = int(2 ** rng.uniform(0, max_exp))
        pad = ((length - 1) * d) // 2 if rng.integers(2) else 0
        kernels.append((w, rng.uniform(-1, 1), d, pad))
    return kernels


def rocket(X, train, y_train, n_kernels=2000):
    rng = np.random.default_rng(SEED)
    Xs = (X - X[train].mean()) / (X[train].std() + 1e-12)     # one scale for all cells
    F = rocket_features(Xs, make_kernels(X.shape[1], n_kernels, rng))
    sc = StandardScaler().fit(F[train])
    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), class_weight="balanced")
    clf.fit(sc.transform(F[train]), y_train)
    return clf.decision_function(sc.transform(F))


def lstm_ae(X, train, hidden=16, epochs=300):
    import torch
    from torch import nn
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    mu, sd = X[train].mean(), X[train].std() + 1e-12
    x = torch.tensor((X - mu) / sd, dtype=torch.float32).unsqueeze(-1)   # (cells, cycles, 1)

    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(1, hidden, batch_first=True)
            self.dec = nn.LSTM(hidden, hidden, batch_first=True)
            self.out = nn.Linear(hidden, 1)

        def forward(self, s):
            _, (h, _) = self.enc(s)                                   # h: (1, cells, hidden)
            code = h[-1].unsqueeze(1).repeat(1, s.shape[1], 1)        # repeat the code per cycle
            y, _ = self.dec(code)
            return self.out(y)

    model = AE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xt = x[torch.from_numpy(np.flatnonzero(train))]
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(xt) - xt) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return ((model(x) - x) ** 2).mean(dim=(1, 2)).numpy()


def have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------ all scores
def all_scores(Q, labels_cells):
    train = (labels_cells["split"] == "train").to_numpy()
    y_train = labels_cells["short_rel"].to_numpy()[train]
    dQ = Q - Q[:, REF - 1:REF, :]
    W = PCA(n_components=K, random_state=SEED).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_
    series = build_series(Q)
    torch_ok = have_torch()
    if not torch_ok:
        print("PyTorch not installed: lstm_ae is skipped.")
    failed = {}

    out = {}
    for N in NS:
        s = {OURS: np.log10(np.linalg.norm(dQ[:, N - 1, :] @ W.T, axis=1) + 1e-12),
             "dq_logvar": np.log10(dQ[:, N - 1, :].var(axis=1) + 1e-12)}
        for inp in INPUTS:
            X = window(series[inp], N)
            print(f"  N = {N:3d}, input {inp:5s} ({X.shape[1]} cycles) ...", flush=True)
            s[f"arima[{inp}]"] = per_cell(_arima, X)
            s[f"holt[{inp}]"] = per_cell(_holt, X)
            s[f"kalman[{inp}]"] = per_cell(_kalman, X)
            s[f"cusum[{inp}]"] = np.array([_cusum(row) for row in X])
            s[f"dtw_knn[{inp}]"] = dtw_knn(X, train)
            if torch_ok:
                try:
                    s[f"lstm_ae[{inp}]"] = lstm_ae(X, train)
                except Exception as e:               # never let the optional model stop the run
                    print(f"    lstm_ae failed ({e}); skipped")
                    torch_ok = False
            s[f"rocket_SUPERVISED[{inp}]"] = rocket(X, train, y_train)
        for name, v in s.items():                     # a failed fit gets the median score
            bad = ~np.isfinite(v)
            if bad.any():
                failed[(name, N)] = int(bad.sum())
                v[bad] = np.nanmedian(v)
        out[N] = s
    if failed:
        print("Fits that failed and were given the median score:",
              ", ".join(f"{m} N={n}: {c}" for (m, n), c in failed.items()))
    return out


# ------------------------------------------------------------------ evaluation
def rank_within(score, life, batch):
    r = [spearmanr(score[batch == b], -life[batch == b]).correlation for b in np.unique(batch)]
    return float(np.nanmean(r))


def main():
    data = np.load(CURVES, allow_pickle=True)
    cid = data["cell_ids"]
    Q = data["Q"].astype(float)
    labels = load_labels()
    lab = labels.set_index("cell_id").loc[cid]

    print("Scoring every model (ARIMA and Kalman fits take a few minutes) ...")
    scores = all_scores(Q, lab)
    order = [OURS, "dq_logvar"] + [m for t in TS_MODELS for inp in INPUTS
                                   if (m := f"{t}[{inp}]") in scores[NS[0]]]

    # absolute performance
    rows = []
    for split in SPLITS:
        m = (lab["split"] == split).to_numpy()
        y, batch, life = lab["short_rel"].to_numpy()[m], lab["batch"].to_numpy()[m], lab["cycle_life"].to_numpy()[m]
        for N in NS:
            for name in order:
                v = scores[N][name][m]
                rows.append({"split": split, "model": name, "N": N,
                             "auc_rel": auc_within(y, v, batch), "rank_corr_within": rank_within(v, life, batch)})
    res = pd.DataFrame(rows)
    OUT_AUC.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_AUC, index=False)
    for split, title in SPLITS.items():
        t = res[res.split == split]
        print(f"\n{title}: batch-safe AUC (0.5 = guessing, 1 = perfect)")
        print(t.pivot(index="model", columns="N", values="auc_rel").reindex(order).round(2).to_string())
        print(f"{title}: within-batch rank correlation (+1 = perfect order)")
        print(t.pivot(index="model", columns="N", values="rank_corr_within").reindex(order).round(2).to_string())

    # paired tests: our model vs every time-series model
    rng = np.random.default_rng(SEED)
    rows = []
    versus = [m for m in order if m != OURS]
    for split in SPLITS:
        m = (lab["split"] == split).to_numpy()
        y, batch = lab["short_rel"].to_numpy()[m], lab["batch"].to_numpy()[m]
        for N in NS:
            for name in versus:
                d, lo, hi, p = paired_test(scores[N][OURS][m], scores[N][name][m], y, batch, rng)
                rows.append({"split": split, "model": name, "N": N, "delta": d, "lo": lo, "hi": hi, "p": p})
    cmp_ = pd.DataFrame(rows)
    cmp_["p_holm"] = cmp_.groupby("split")["p"].transform(holm)
    cmp_.to_csv(OUT_CMP, index=False)
    for split, title in SPLITS.items():
        t = cmp_[cmp_.split == split].copy()
        t["cell"] = (t.delta.map("{:+.2f}".format) + " [" + t.lo.map("{:+.2f}".format) + ", "
                     + t.hi.map("{:+.2f}".format) + "]" + np.where(t.p_holm < 0.05, " *", "  "))
        print(f"\n{title}: AUC({OURS}) - AUC(model), 95% interval  (positive = our model better, "
              "* = significant after Holm)")
        print(t.pivot(index="model", columns="N", values="cell").reindex(versus).to_string())

    # figure 1: AUC vs N
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, (split, title) in zip(axes, SPLITS.items()):
        t = res[res.split == split]
        for i, name in enumerate(order):
            r = t[t.model == name]
            style = dict(color="black", lw=3) if name == OURS else \
                dict(color="grey", lw=2, ls="--") if name == "dq_logvar" else \
                dict(color=cmap(TS_MODELS.index(name.split("[")[0]) % 10), lw=1.3,
                     ls="-" if name.endswith("[drift]") else ":")
            ax.plot(r.N, r.auc_rel, marker="o", ms=3, label=name, **style)
        ax.axhline(0.5, color="lightgrey", lw=1)
        ax.set(title=title, xlabel="Cycles used (N)", xticks=NS)
    axes[0].set_ylabel("Batch-safe AUC")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Our model (black) vs standard time-series models: solid = drift input, dotted = capacity input")
    fig.tight_layout(rect=[0, 0.12, 1, 0.95])
    fig.savefig(FIG_AUC, dpi=150)

    # figure 2: forest plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(versus) + 2), sharey=True)
    ypos = np.arange(len(versus))[::-1]
    for ax, (split, title) in zip(axes, SPLITS.items()):
        for N, off, color in [(40, 0.15, "#1f77b4"), (60, -0.15, "#ff7f0e")]:
            t = cmp_[(cmp_.split == split) & (cmp_.N == N)].set_index("model").loc[versus]
            ax.errorbar(t.delta, ypos + off, xerr=[t.delta - t.lo, t.hi - t.delta], fmt="o",
                        color=color, capsize=3, label=f"N = {N}")
            for yy, (_, row) in zip(ypos + off, t.iterrows()):
                if row.p_holm < 0.05:
                    ax.text(row.hi + 0.02, yy, "*", va="center", fontsize=14, color=color)
        ax.axvline(0, color="grey", lw=1)
        t_all = cmp_[(cmp_.split == split) & cmp_.N.isin([40, 60])]
        ax.set_xlim(min(-0.1, t_all.lo.min() - 0.05), t_all.hi.max() + 0.12)
        ax.set(title=f"{title}: AUC({OURS}) - AUC(other)\nright of 0 = our model better",
               xlabel="Difference in batch-safe AUC (95% interval)")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(versus)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIG_CMP, dpi=150)
    print(f"\nSaved {OUT_AUC}\nSaved {OUT_CMP}\nSaved {FIG_AUC}\nSaved {FIG_CMP}")


if __name__ == "__main__":
    main()