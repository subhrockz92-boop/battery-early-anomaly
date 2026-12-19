"""R00: every result of the interim-v2 paper, recomputed into the results registry (Phase 1).

This is the baseline the generators (make_tables / make_numbers / make_figures / check_numbers) are
built and tested on. Phase-2 experiments add their own CSVs next to it.

Scores are computed with the EXISTING code in src/ (same functions, same model seeds), so every point
estimate equals the paper (checked in Phase 0.2). What changes:
  - batch 3 is called 'validation' (rule 3);
  - Severson CIs and paired p-values come from revision/stats.py: 2,000 within-batch resamples, all methods
    on the same resample, SEED = 2027 (rule 6). They therefore differ slightly from v2 (seed 0);
  - the label-efficiency draws use SEED = 2027;
  - HUST pre-registered results (Table 4, Fig. 4 bands) are recomputed with the ORIGINAL seed-0 random
    sequence of src/hust_score.py and are identical to v2 (rule 4). New HUST analyses (shape/shift parts)
    use SEED = 2027 and are labelled 'exploratory (not pre-registered)'.

Run from the project root:   python revision/r00_paper_v2.py
Outputs:
  results/revision/R00_v2.csv                 registry rows (see revision/registry.py)
  results/revision/R00_v2_pca_components.csv  voltage grid x 5 PCA drift shapes (Fig. 2)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stats  # noqa: E402  (also puts src/ on the path)
from registry import OUTDIR, Registry  # noqa: E402

import alarms as src_alarms  # noqa: E402
import compare as src_compare  # noqa: E402
import evaluate as src_evaluate  # noqa: E402
import hust_score as src_hust  # noqa: E402
import run_baselines as src_base  # noqa: E402
import ts_models as src_ts  # noqa: E402

ROOT = HERE.parent
CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
FEATURES = ROOT / "data" / "processed" / "features.csv"
REF, K = 10, 5
NS_ALL = [10, 20, 40, 60, 100]
NS = [20, 40, 60, 100]
SPLITS = ["test", "validation"]
PREREG = "pre-registered (commit 71d49c2)"
EXPLOR = "exploratory (not pre-registered)"
T1_VERSUS = ["dq_logvar", "dq_logvar_smooth", "pca_lr_SUPERVISED", "logreg_SUPERVISED",
             "isolation_forest", "lof", "mahalanobis", "capacity_slope"]      # src/compare.py Part 2
TS_VERSUS = ["dq_logvar_point"] + [f"{m}[{i}]" for m in src_ts.TS_MODELS for i in src_ts.INPUTS]
INPUTS = {"capacity_slope": "capacity series", "dq_logvar": "dQ curve, 1000 pts",
          "dq_logvar_point": "dQ curve, 200 pts", "dq_logvar_smooth": "drift series",
          "pca_drift": "dQ curve, 200 pts", "pc3_signed": "PCA code", "pca_lr_SUPERVISED": "PCA code",
          "shape_only": "dQ curve, 200 pts", "shift_only": "dQ curve, 200 pts", "full_size": "dQ curve, 200 pts"}
for m in ["isolation_forest", "lof", "mahalanobis", "logreg_SUPERVISED"]:
    INPUTS[m] = "15 features"
    INPUTS[m + "_dq"] = "5 drift statistics"


def inp(m):
    if "[" in m:
        return {"cap": "capacity series", "drift": "drift series"}[m[:-1].split("[")[1]]
    return INPUTS.get(m, "")


# ------------------------------------------------------------------ Severson scores
def severson_scores():
    lab0 = src_evaluate.load_labels()                    # original split names (needed by src code)
    ids = lab0["cell_id"].to_numpy()
    labi = lab0.set_index("cell_id")
    feats = pd.read_csv(FEATURES)
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]
    train_ids = labi.index[labi["split"] == "train"]
    y550 = (labi.loc[train_ids, "cycle_life"] < 550).astype(int).to_numpy()   # as src/run_baselines.py

    S = {}
    for N in NS_ALL:
        df = feats[feats["N"] == N].set_index("cell_id").loc[ids, cols]
        tr = df.loc[train_ids]
        S[N] = {name: pd.Series(fn(tr, df, y550), index=ids) for name, fn in src_base.MODELS.items()}

    cmp_ = src_compare.all_scores(lab0)
    for N in NS:
        for name in ["dq_logvar", "logreg_SUPERVISED", "isolation_forest", "capacity_slope"]:
            assert np.allclose(cmp_[N][name].loc[ids], S[N][name].loc[ids]), (name, N)
        for name in ["dq_logvar_smooth", "pca_drift", "pc3_signed", "pca_lr_SUPERVISED"]:
            S[N][name] = cmp_[N][name]

    data = np.load(CURVES, allow_pickle=True)
    cid = data["cell_ids"]
    Q = data["Q"].astype(float)
    print("Time-series models (src/ts_models.py) ...", flush=True)
    tsS = src_ts.all_scores(Q, labi.loc[cid])
    dQ = Q - Q[:, REF - 1:REF, :]
    for N in NS:
        for name, v in tsS[N].items():
            if name == "pca_drift":
                assert np.allclose(v, S[N]["pca_drift"].loc[cid])
                continue
            S[N]["dq_logvar_point" if name == "dq_logvar" else name] = pd.Series(v, index=cid)
        x = dQ[:, N - 1, :]                                # drift decomposition, as src/why_drift.py
        S[N]["shape_only"] = pd.Series(np.log10(x.var(axis=1) + 1e-12), index=cid)
        S[N]["shift_only"] = pd.Series(-x.mean(axis=1), index=cid)
        S[N]["full_size"] = pd.Series(np.log10((x ** 2).mean(axis=1) + 1e-12), index=cid)
        S[N]["l2_norm"] = pd.Series(np.linalg.norm(x, axis=1), index=cid)
    return S, dQ, cid, data["voltage"]


def severson_eval(reg, S):
    L = stats.labels(0.25).set_index("cell_id")
    deltas = []
    for split in SPLITS:
        d = L[L["split"] == split]
        ids, y, b, life = d.index, d["short_rel"].to_numpy(), d["batch"].to_numpy(), d["cycle_life"].to_numpy()
        y550 = (life < 550).astype(int)
        for N in NS_ALL:
            t0 = time.time()
            names = [m for m in S[N] if m != "l2_norm"]
            sc = {m: S[N][m].loc[ids].to_numpy() for m in names}
            ref = "pca_drift" if "pca_drift" in sc else None
            res = stats.joint_bootstrap(sc, y, b, ref=ref)
            for _, r in res.iterrows():
                reg.add(r["method"], "auc_batchsafe", r["value"], input=inp(r["method"]), split=split, N=N,
                        ci_low=r["ci_low"], ci_high=r["ci_high"], notes="batch-safe label q=0.25 (Eq. 1-2)")
                if ref and r["method"] != ref:
                    deltas.append(dict(method=r["method"], split=split, N=N, delta=r["delta"],
                                       lo=r["delta_low"], hi=r["delta_high"], p=r["p"]))
                reg.add(r["method"], "rho_within", stats.rho_within(sc[r["method"]], life, b),
                        input=inp(r["method"]), split=split, N=N, notes="Eq. 3")
            if split == "test":
                pooled = stats.joint_bootstrap(sc, y550, b, metric=stats.auc_pooled)
                for _, r in pooled.iterrows():
                    reg.add(r["method"], "auc_pooled_550", r["value"], input=inp(r["method"]), split=split,
                            N=N, ci_low=r["ci_low"], ci_high=r["ci_high"],
                            notes="original metric: label life < 550, AUC over all test cells")
                    reg.add(r["method"], "auc_batch2_membership", stats.fast_auc((b == 2).astype(int), sc[r["method"]]),
                            input=inp(r["method"]), split=split, N=N, notes="AUC of the score for 'cell is in batch 2'")
            print(f"  {split} N={N}: {len(names)} methods, {time.time() - t0:.0f}s", flush=True)

    D = pd.DataFrame(deltas)
    for fam, members in [("T1: ours vs baselines (src/compare.py Part 2)", T1_VERSUS),
                         ("T2: ours vs time-series models (src/ts_models.py)", TS_VERSUS)]:
        for split in SPLITS:
            t = D[(D.split == split) & D.method.isin(members) & D.N.isin(NS)].copy()
            t["p_holm"] = stats.holm(t["p"].to_numpy())
            for _, r in t.iterrows():
                reg.add(r["method"], "delta_auc_vs_ours", r["delta"], input=inp(r["method"]), split=split,
                        N=r["N"], ci_low=r["lo"], ci_high=r["hi"], p_holm=r["p_holm"], p_raw=r["p"],
                        family=f"{fam}, {split}", versus="pca_drift",
                        notes="AUC(ours) - AUC(method), paired bootstrap 2000 within batch, seed 2027")


def label_counts(reg):
    for q in [0.25]:
        L = stats.labels(q)
        for b, g in L.groupby("batch"):
            reg.add("label", "threshold_cycles", g.loc[g.short_rel == 1, "cycle_life"].max(), key=f"batch {b}",
                    notes=f"largest lifetime labelled short-lived, q={q}")
        for (sp, b), g in L.groupby(["split", "batch"]):
            reg.add("label", "n_pos", int(g.short_rel.sum()), split=sp, key=f"batch {b}", notes=f"q={q}")
            reg.add("label", "n_neg", int((1 - g.short_rel).sum()), split=sp, key=f"batch {b}", notes=f"q={q}")
            reg.add("label", "n_life_lt_550", int((g.cycle_life < 550).sum()), split=sp, key=f"batch {b}")
            reg.add("label", "n_cells", len(g), split=sp, key=f"batch {b}")
    L = stats.labels()
    for name, f in [("min_life", np.min), ("median_life", np.median), ("max_life", np.max)]:
        reg.add("label", name, float(f(L.cycle_life)), notes="all 124 Severson cells")
    for sp, g in L.groupby("split"):
        reg.add("label", "n_cells", len(g), split=sp, key="all batches")
    t = L.query("split == 'test'")
    reg.add("batch2_indicator", "auc_pooled_550", stats.fast_auc((t.cycle_life < 550).astype(int).to_numpy(),
                                                                (t.batch == 2).astype(float).to_numpy()),
            split="test", notes="a score equal to 'is batch 2'")


def pca_and_features(reg, S, dQ, cid, voltage):
    L = stats.labels().set_index("cell_id").loc[cid]
    train = (L["split"] == "train").to_numpy()
    pca = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2]))
    W = pca.components_
    for k, r in enumerate(pca.explained_variance_ratio_):
        reg.add("pca_drift", "explained_variance_ratio", r, input="dQ curve, 200 pts", split="train",
                key=f"PC{k + 1}", notes="PCA on 3,690 training drift curves (cycles 11-100), main model")
    comp = pd.DataFrame(W.T, columns=[f"PC{k + 1}" for k in range(K)])
    comp.insert(0, "voltage", voltage)
    comp.to_csv(OUTDIR / "R00_v2_pca_components.csv", index=False)
    for split in SPLITS:
        ids = L.index[L["split"] == split]
        for N in NS:
            reg.add("pca_drift", "spearman_vs_l2norm", spearmanr(S[N]["pca_drift"].loc[ids], S[N]["l2_norm"].loc[ids]).correlation,
                    split=split, N=N, notes="Spearman between our score and ||dQ_N||_2 across cells")
            reg.add("pca_drift", "spearman_vs_full_size", spearmanr(S[N]["pca_drift"].loc[ids], S[N]["full_size"].loc[ids]).correlation,
                    split=split, N=N, notes="as src/why_drift.py (log mean dQ^2)")
            x = dQ[np.isin(cid, ids), N - 1, :]
            m = x.mean(axis=1)
            reg.add("drift", "shift_share_median", float(np.median(m ** 2 / ((x ** 2).mean(axis=1) + 1e-12))),
                    split=split, N=N, notes="median share of the drift energy that is a uniform shift")

    # Table 3 (src/feature_check.py): Spearman(feature, -life), pooled inside the split
    feats = pd.read_csv(FEATURES)
    Lf = stats.labels().set_index("cell_id")
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]
    for split in ["train", "validation"]:
        ids = Lf.index[Lf["split"] == split]
        life = Lf.loc[ids, "cycle_life"]
        for N in [10, 20, 40, 60, 100]:
            f = feats[feats.N == N].set_index("cell_id").loc[ids]
            for c in cols:
                reg.add(c, "spearman_short_pooled", spearmanr(f[c], -life).correlation, input="feature",
                        split=split, N=N, notes="Spearman(feature, -lifetime), pooled over the split (Table 3)")
    # Sec. V-B (src/feature_check.py): distance from the centre, training cells, OLD label (< 550)
    ids = Lf.index[Lf["split"] == "train"]
    short = (Lf.loc[ids, "cycle_life"] < 550).to_numpy()
    for N in [10, 20, 40, 60, 100]:
        X = StandardScaler().fit_transform(feats[feats.N == N].set_index("cell_id").loc[ids, cols])
        dist = np.linalg.norm(X - X.mean(axis=0), axis=1)
        for grp, msk in [("short_550", short), ("long_550", ~short)]:
            reg.add("15 standardised features", "mean_distance_from_centre", dist[msk].mean(), split="train", N=N,
                    key=grp, notes="Euclidean distance to the training mean, standardised 15 features, label life<550")

    # Sec. V-C label efficiency (src/shape_labels.py part C), draws with SEED
    Lt = L
    ytr = Lt["short_rel"].to_numpy()[train]
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    rng = np.random.default_rng(stats.SEED)
    for N in [40, 60, 100]:
        Z = dQ[:, N - 1, :] @ W.T
        for k in [6, 10, 20, len(ytr)]:
            draws = 1 if k >= len(ytr) else 30
            res = {sp: [] for sp in SPLITS}
            for _ in range(draws):
                if k >= len(ytr):
                    idx = np.arange(len(ytr))
                else:
                    n_pos = max(2, round(k * len(pos) / len(ytr)))
                    idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, k - n_pos, replace=False)])
                sc = StandardScaler().fit(Z[train][idx])
                mdl = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(Z[train][idx]), ytr[idx])
                s = mdl.predict_proba(sc.transform(Z))[:, 1]
                for sp in SPLITS:
                    m = (Lt["split"] == sp).to_numpy()
                    res[sp].append(stats.auc_within(Lt["short_rel"].to_numpy()[m], s[m], Lt["batch"].to_numpy()[m]))
            for sp in SPLITS:
                reg.add("pca_lr_SUPERVISED", "auc_batchsafe_mean_draws", np.mean(res[sp]), input="PCA code",
                        split=sp, N=N, key=f"k={k}", notes=f"{draws} random draws of k labelled training cells")
                reg.add("pca_lr_SUPERVISED", "auc_batchsafe_sd_draws", np.std(res[sp]), input="PCA code",
                        split=sp, N=N, key=f"k={k}")
    return W


# ------------------------------------------------------------------ HUST
def hust(reg):
    data = np.load(src_hust.CURVES, allow_pickle=True)
    ids = data["cell_ids"]
    life = data["n_cycles_stored"].astype(float)
    y = (life <= np.quantile(life, 0.25)).astype(int)
    cap = src_hust.load_capacity(ids)
    reg.add("label", "threshold_cycles", float(np.quantile(life, 0.25)), dataset="hust", split="hust", notes="q=0.25")
    reg.add("label", "n_pos", int(y.sum()), dataset="hust", split="hust")
    reg.add("label", "n_neg", int((1 - y).sum()), dataset="hust", split="hust")
    for name, f in [("min_life", np.min), ("median_life", np.median), ("max_life", np.max)]:
        reg.add("label", name, float(f(life)), dataset="hust", split="hust", notes="77 HUST cells")

    # exact replica of src/hust_score.py main(): same seed-0 random stream, same order
    rng = np.random.default_rng(src_hust.SEED)
    sc_by = {}
    for curve in src_hust.CURVE_ORDER:
        sc = src_hust.all_scores(src_hust.fill_edges(data[f"Q_{curve}"].astype(float)), cap)
        sc_by[curve] = sc
        tag = PREREG if curve != "charge5c" else "exploratory (pre-registered as exploratory curve)"
        for N in src_hust.NS:
            for m in src_hust.METHODS:
                a, lo, hi = src_hust.auc_ci(y, sc[N][m], rng)
                reg.add(m, "auc", a, input=curve, dataset="hust", split="hust", N=N, ci_low=lo, ci_high=hi,
                        key=curve, notes=f"{tag}; 5-fold cross-fitting seed 0; bootstrap seed 0")
                reg.add(m, "rho", spearmanr(sc[N][m], -life).correlation, input=curve, dataset="hust",
                        split="hust", N=N, key=curve, notes=tag)
    for curve, N, role in [("charge1c", 100, "primary"), ("charge1c", 200, "secondary"), ("dis_stage3", 100, "secondary")]:
        s = sc_by[curve][N]
        a, lo, hi = src_hust.auc_ci(y, s["pca_drift"], rng)
        reg.add("pca_drift", "auc_H1", a, input=curve, dataset="hust", split="hust", N=N, ci_low=lo, ci_high=hi,
                key=curve, notes=f"{PREREG}; H1 ({role})")
        pairs = {"H2": "dq_logvar", "H3": "isolation_forest", "H4": "capacity_slope"}
        comp = {h: src_hust.paired(y, s["pca_drift"], s[m], rng) for h, m in pairs.items()}
        adj = dict(zip(comp, src_hust.holm([c[3] for c in comp.values()])))
        for h, m in pairs.items():
            d, dlo, dhi, p = comp[h]
            reg.add(m, "delta_auc_vs_ours", d, input=curve, dataset="hust", split="hust", N=N, ci_low=dlo,
                    ci_high=dhi, p_holm=adj[h], p_raw=p, versus="pca_drift", key=f"{curve} {h}",
                    family=f"HUST H2-H4, {curve}, N={N}", notes=f"{PREREG}; {h} ({role})")
    ours = {N: src_hust.auc(y, sc_by["charge1c"][N]["pca_drift"]) for N in src_hust.NS}
    hit = [n for n in src_hust.NS if ours[n] >= 0.8]
    reg.add("pca_drift", "first_N_auc_ge_0.8", hit[0] if hit else np.nan, input="charge1c", dataset="hust",
            split="hust", key="charge1c", notes=f"{PREREG}; H5")

    # exploratory: drift decomposition on HUST (src/why_drift.py), CIs with SEED
    for curve in ["charge1c", "dis_stage3"]:
        Qh = src_hust.fill_edges(data[f"Q_{curve}"].astype(float))
        dQh = Qh - Qh[:, REF - 1:REF, :]
        for N in src_hust.NS:
            x = dQh[:, N - 1, :]
            sc = {"shape_only": np.log10(x.var(axis=1) + 1e-12), "shift_only": -x.mean(axis=1),
                  "full_size": np.log10((x ** 2).mean(axis=1) + 1e-12), "pca_drift": sc_by[curve][N]["pca_drift"]}
            res = stats.joint_bootstrap(sc, y, np.ones(len(y)), ref="pca_drift")
            for _, r in res.iterrows():
                if r["method"] == "pca_drift":
                    continue
                reg.add(r["method"], "auc", r["value"], input=curve, dataset="hust", split="hust", N=N,
                        ci_low=r["ci_low"], ci_high=r["ci_high"], key=curve, notes=f"{EXPLOR}; bootstrap seed 2027")
            m = x.mean(axis=1)
            reg.add("drift", "shift_share_median", float(np.median(m ** 2 / ((x ** 2).mean(axis=1) + 1e-12))),
                    input=curve, dataset="hust", split="hust", N=N, key=curve, notes=EXPLOR)
            reg.add("pca_drift", "spearman_vs_full_size", spearmanr(sc["pca_drift"], sc["full_size"]).correlation,
                    input=curve, dataset="hust", split="hust", N=N, key=curve, notes=EXPLOR)
    return sc_by, y


# ------------------------------------------------------------------ alarms (src/alarms.py)
def alarm_rows(reg, S, sc_by, y_h):
    L = stats.labels().set_index("cell_id")
    alphas = sorted(set(np.round(np.arange(0.02, 0.41, 0.02), 2)) | {0.05, 0.10, 0.20})
    settings = []
    cid = S[40]["pca_drift"].index
    Lc = L.loc[cid]
    split, short = Lc["split"].to_numpy(), Lc["short_rel"].to_numpy().astype(bool)
    for N in [40, 60, 100]:
        s = S[N]["pca_drift"].to_numpy()
        cal = s[(split == "train") & ~short]
        for sp in SPLITS:
            m = split == sp
            settings.append(("severson", sp, N, src_alarms.p_values(cal, s[m]), short[m], len(cal), len(cal),
                             "calibration = normal training cells (batches 1-2)"))
    folds = list(KFold(src_hust.FOLDS, shuffle=True, random_state=src_hust.SEED).split(np.arange(len(y_h))))
    short_h = y_h.astype(bool)
    for N in [100, 150, 200]:
        s = sc_by["charge1c"][N]["pca_drift"]
        p = np.empty(len(s))
        ncal = []
        for tr, te in folds:
            p[te] = src_alarms.p_values(s[tr][~short_h[tr]], s[te])
            ncal.append(int((~short_h[tr]).sum()))
        settings.append(("hust", "hust", N, p, short_h, min(ncal), max(ncal),
                         "calibration = normal cells of the other 4 folds (alarms were not part of the pre-registration)"))
    for ds, sp, N, p, yy, nmin, nmax, note in settings:
        reg.add("pca_drift", "n_calibration_min", nmin, dataset=ds, split=sp, N=N, notes=note)
        reg.add("pca_drift", "n_calibration_max", nmax, dataset=ds, split=sp, N=N, notes=note)
        reg.add("pca_drift", "p_value_resolution", 1 / (nmax + 1), dataset=ds, split=sp, N=N, notes="1/(n_cal+1)")
        for a in alphas:
            c = src_alarms.counts(p, yy, a)
            key = f"alpha={a:.2f}"
            for metric, v in [("alarm_hits", c["hits"]), ("alarm_false", c["false_alarms"]),
                              ("alarm_n_short", int(yy.sum())), ("alarm_n_normal", int((~yy).sum())),
                              ("alarm_caught_pct", c["caught (%)"]), ("alarm_false_pct", c["false-alarm rate (%)"]),
                              ("alarm_precision_pct", c["precision (%)"])]:
                reg.add("pca_drift", metric, v, dataset=ds, split=sp, N=N, key=key, notes=note)


def main():
    t0 = time.time()
    reg = Registry("R00_v2")
    S, dQ, cid, voltage = severson_scores()
    print(f"Severson scores done ({time.time() - t0:.0f}s); bootstrapping ...", flush=True)
    severson_eval(reg, S)
    label_counts(reg)
    pca_and_features(reg, S, dQ, cid, voltage)
    print(f"Severson done ({time.time() - t0:.0f}s); HUST ...", flush=True)
    sc_by, y_h = hust(reg)
    alarm_rows(reg, S, sc_by, y_h)
    reg.save()
    print(f"[R00 total {time.time() - t0:.0f}s, seed {stats.SEED} for new random steps]")


if __name__ == "__main__":
    main()
