"""Phase 0.2: compare the re-run of the existing pipeline (sandbox from reproduce_pipeline.sh) with
(a) every result number quoted in the interim-v2 paper, and (b) the result files already in results/.

Usage (from the project root):
    python revision/compare_reproduction.py <sandbox_dir>
Outputs:
    results/revision/baseline_reproduction.csv   one row per paper number:
        item, where, paper_value, reproduced_value, abs_diff, tol, ok, source, notes
    results/revision/baseline_reproduction_files.csv   sandbox file vs existing file: identical or max diff
A number "reproduces" when |round(reproduced, decimals shown in the paper) - paper_value| <= tol
(tol = 0.01 for AUCs / correlations / differences, 0 for counts, 0.005 for p-values).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision" / "baseline_reproduction.csv"
OUT_FILES = ROOT / "results" / "revision" / "baseline_reproduction_files.csv"

BOX = Path(sys.argv[1]).resolve()
R = BOX / "results"
LOG = BOX / "logs"
rows = []


def add(item, where, paper, repro, source, tol=0.01, decimals=2, notes=""):
    repro = float(repro) if repro is not None else np.nan
    shown = round(repro, decimals) if np.isfinite(repro) else np.nan
    diff = abs(shown - paper) if np.isfinite(shown) else np.nan
    rows.append({"item": item, "where": where, "paper_value": paper, "reproduced_value": repro,
                 "reproduced_rounded": shown, "abs_diff": diff, "tol": tol,
                 "ok": bool(np.isfinite(diff) and diff <= tol + 1e-9), "source": source, "notes": notes})


def log(name):
    return (LOG / f"{name}.txt").read_text()


# ------------------------------------------------------------------ data
res = pd.read_csv(R / "results.csv")
ts = pd.read_csv(R / "ts_models.csv")
cts = pd.read_csv(R / "comparisons_ts.csv")
cmp2 = pd.read_csv(R / "comparisons_pca_drift.csv")
hust = pd.read_csv(R / "hust_results.csv")
alarms = pd.read_csv(R / "alarms.csv")
labels = pd.read_csv(BOX / "data" / "processed" / "labels.csv")
feats = pd.read_csv(BOX / "data" / "processed" / "features.csv")
SPL = {"test": "test", "val": "secondary_test"}


def r(model, N, split, metric="auc_rel", cutoff=550):
    t = res[(res.model == model) & (res.N == N) & (res.split == split) & (res.cutoff == cutoff)]
    assert len(t) == 1, (model, N, split, len(t))
    return t[metric].iloc[0]


def tsv(model, N, split, metric="auc_rel"):
    t = ts[(ts.model == model) & (ts.N == N) & (ts.split == split)]
    assert len(t) == 1, (model, N, split)
    return t[metric].iloc[0]


# ------------------------------------------------------------------ Table 1
T1 = {  # paper row -> (source, model, {N: (test, batch3)})
    "Ours (PCA drift)": ("results", "pca_drift", {20: (.74, .50), 40: (.94, .79), 60: (.96, .80), 100: (.96, .78)}),
    "Drift formula [1]": ("results", "dq_logvar", {20: (.70, .44), 40: (.93, .79), 60: (.96, .81), 100: (.98, .79)}),
    "Capacity fade": ("results", "capacity_slope", {20: (.61, .49), 40: (.60, .53), 60: (.60, .56), 100: (.70, .62)}),
    "Isolation Forest": ("results", "isolation_forest", {20: (.44, .27), 40: (.59, .38), 60: (.59, .37), 100: (.61, .55)}),
    "LOF": ("results", "lof", {20: (.48, .50), 40: (.56, .45), 60: (.56, .35), 100: (.60, .56)}),
    "Mahalanobis": ("results", "mahalanobis", {20: (.47, .45), 40: (.62, .42), 60: (.67, .35), 100: (.64, .57)}),
    "Holt, capacity": ("ts", "holt[cap]", {20: (.67, .59), 40: (.81, .61), 60: (.73, .66), 100: (.89, .78)}),
    "Logistic regr. (supervised)": ("results", "logreg_SUPERVISED", {20: (.46, .29), 40: (.72, .54), 60: (.80, .62), 100: (.80, .64)}),
}
for row, (src, model, vals) in T1.items():
    for N, (pt, pv) in vals.items():
        for split, pv_ in [("test", pt), ("secondary_test", pv)]:
            v = r(model, N, split) if src == "results" else tsv(model, N, split)
            add(f"T1 {row} N={N} {'test' if split == 'test' else 'batch3'}", "Table 1", pv_, v,
                f"{'results.csv' if src == 'results' else 'ts_models.csv'}:{model}")

# ------------------------------------------------------------------ Table 2
T2 = {  # model: {(split, N): (cap, cap_star, drift, drift_star)}
    "arima": {("test", 40): (.50, 1, .52, 0), ("test", 60): (.49, 1, .39, 1), ("secondary_test", 40): (.49, 0, .36, 0), ("secondary_test", 60): (.37, 0, .37, 0)},
    "holt": {("test", 40): (.81, 0, .61, 1), ("test", 60): (.73, 1, .74, 0), ("secondary_test", 40): (.61, 0, .61, 0), ("secondary_test", 60): (.66, 0, .54, 0)},
    "kalman": {("test", 40): (.76, 0, .62, 0), ("test", 60): (.71, 0, .66, 0), ("secondary_test", 40): (.57, 0, .54, 0), ("secondary_test", 60): (.63, 0, .58, 0)},
    "cusum": {("test", 40): (.70, 1, .66, 0), ("test", 60): (.75, 1, .68, 0), ("secondary_test", 40): (.70, 0, .43, 0), ("secondary_test", 60): (.61, 0, .48, 0)},
    "dtw_knn": {("test", 40): (.54, 1, .42, 1), ("test", 60): (.57, 1, .42, 1), ("secondary_test", 40): (.81, 0, .32, 0), ("secondary_test", 60): (.83, 0, .23, 0)},
    "lstm_ae": {("test", 40): (.68, 0, .38, 1), ("test", 60): (.80, 0, .39, 1), ("secondary_test", 40): (.66, 0, .24, 0), ("secondary_test", 60): (.61, 0, .19, 0)},
    "rocket_SUPERVISED": {("test", 40): (.66, 1, .74, 0), ("test", 60): (.70, 0, .72, 0), ("secondary_test", 40): (.71, 0, .85, 0), ("secondary_test", 60): (.68, 0, .73, 0)},
}
for model, cells in T2.items():
    for (split, N), (c, cs, d, ds) in cells.items():
        sp = "test" if split == "test" else "batch3"
        for inp, val, star in [("cap", c, cs), ("drift", d, ds)]:
            name = f"{model}[{inp}]"
            add(f"T2 {name} N={N} {sp}", "Table 2", val, tsv(name, N, split), f"ts_models.csv:{name}")
            q = cts[(cts.model == name) & (cts.N == N) & (cts.split == split)].p_holm.iloc[0]
            add(f"T2 {name} N={N} {sp} significance star", "Table 2", star, float(q < 0.05),
                f"comparisons_ts.csv:{name} p_holm={q:.3f}", tol=0, decimals=0)
for N, (t, v) in {40: (.94, .79), 60: (.96, .80)}.items():
    add(f"T2 Ours N={N} test", "Table 2", t, tsv("pca_drift", N, "test"), "ts_models.csv:pca_drift")
    add(f"T2 Ours N={N} batch3", "Table 2", v, tsv("pca_drift", N, "secondary_test"), "ts_models.csv:pca_drift")

# ------------------------------------------------------------------ Table 3 (feature_check.py: Spearman with -life, pooled over the split)
lab = labels.set_index("cell_id")


def fcorr(col, N, split):
    ids = lab.index[lab.split == split]
    f = feats[feats.N == N].set_index("cell_id").loc[ids, col]
    return spearmanr(f, -lab.loc[ids, "cycle_life"]).correlation


for desc, col, N, pt, pv in [("Internal resistance, cycle 2", "ir_cycle2", 100, .73, -.19),
                             ("Charge time, first 5 cycles", "chargetime_first5", 100, -.50, -.08),
                             ("Capacity at cycle 2", "qd_cycle2", 100, -.48, -.20),
                             ("dQ log-variance (N=100)", "dq_logvar", 100, .79, .76),
                             ("dQ log-minimum (N=100)", "dq_logmin", 100, .78, .74),
                             ("dQ mean (N=100)", "dq_mean", 100, -.78, -.72)]:
    add(f"T3 {desc} train", "Table 3", pt, fcorr(col, N, "train"), f"features.csv:{col}")
    add(f"T3 {desc} batch3", "Table 3", pv, fcorr(col, N, "secondary_test"), f"features.csv:{col}")

# ------------------------------------------------------------------ Table 4 and Sec. V-E (HUST)
h17 = log("step17_hust_score")
pre = h17.split("===== PRE-REGISTERED TESTS")[1].split("=====")[1]
m = re.search(r"H1 .*?AUC ([\d.]+) \[([\d.]+), ([\d.]+)\]", pre)
for k, p in zip(["H1 AUC", "H1 lo", "H1 hi"], [.87, .78, .94]):
    add(f"T4 {k}", "Table 4", p, float(m.group(["H1 AUC", "H1 lo", "H1 hi"].index(k) + 1)), "step17 log")
m = re.search(r"H2 .*?diff ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", pre)
for i, (k, p) in enumerate(zip(["diff", "lo", "hi"], [.59, .42, .74])):
    add(f"T4 H2 {k}", "Table 4", p, float(m.group(i + 1)), "step17 log")
for h, d, p in [("H3", .19, .004), ("H4", .22, .021)]:
    m = re.search(h + r" .*?diff ([+-][\d.]+) .*?p_Holm ([\d.]+)", pre)
    add(f"T4 {h} diff", "Table 4", d, float(m.group(1)), "step17 log")
    add(f"T4 {h} p_Holm", "Table 4", p, float(m.group(2)), "step17 log", tol=0.0005, decimals=3)
m = re.search(r"H5 .*?first N = (\d+)", pre)
add("T4 H5 first N with AUC>=0.8", "Table 4", 100, float(m.group(1)), "step17 log", tol=0, decimals=0)
passes = len(re.findall(r"-> PASS", pre))
add("Sec V-E: predictions that held (of 5)", "Abstract, Sec V-E", 4, passes, "step17 log", tol=0, decimals=0)


def hv(curve, method, N):
    return hust[(hust.curve == curve) & (hust.method == method) & (hust.N == N)].auc.iloc[0]


add("Sec V-E: HUST ours N=100", "Abstract, Sec V-E", .87, hv("charge1c", "pca_drift", 100), "hust_results.csv")
add("Sec V-E: HUST ours N=150", "Sec V-E", .93, hv("charge1c", "pca_drift", 150), "hust_results.csv")
form = [hv("charge1c", "dq_logvar", n) for n in [20, 30, 50, 100, 150, 200]]
add("Sec V-E: HUST drift formula min over N", "Sec V-E", .28, min(form), "hust_results.csv")
add("Sec V-E: HUST drift formula max over N", "Sec V-E", .31, max(form), "hust_results.csv")
early = [hv("charge1c", "pca_drift", n) for n in [20, 30, 50]]
add("Sec V-E: HUST ours N<=50 min", "Sec V-E", .42, min(early), "hust_results.csv")
add("Sec V-E: HUST ours N<=50 max", "Sec V-E", .48, max(early), "hust_results.csv")
add("Sec V-E: HUST secondary curve ours N=100", "Sec V-E", .76, hv("dis_stage3", "pca_drift", 100), "hust_results.csv")
rej = [hv("charge5c", "pca_drift", n) for n in [20, 30, 50, 100, 150, 200]]
add("Sec V-E: HUST rejected curve ours min", "Sec V-E", .29, min(rej), "hust_results.csv")
add("Sec V-E: HUST rejected curve ours max", "Sec V-E", .45, max(rej), "hust_results.csv")

# ------------------------------------------------------------------ Sec. III-C (labels)
lab_b = labels.copy()
lab_b["thr"] = lab_b.groupby("batch").cycle_life.transform(lambda x: x.quantile(0.25))
for b, p in [(1, 702), (2, 461), (3, 825)]:
    g = lab_b[lab_b.batch == b]
    add(f"Sec III-C: batch {b} short-life threshold (max life of positives)", "Sec III-C", p,
        g[g.cycle_life <= g.thr].cycle_life.max(), "labels.csv", tol=0, decimals=0)
test = labels[labels.split == "test"]
for b, n_s, n in [(2, 20, 22), (1, 1, 21)]:
    g = test[test.batch == b]
    add(f"Sec III-C: test batch {b} cells with life<550", "Sec III-C", n_s, (g.cycle_life < 550).sum(), "labels.csv", tol=0, decimals=0)
    add(f"Sec III-C: test batch {b} cells", "Sec III-C", n, len(g), "labels.csv", tol=0, decimals=0)
hl = np.load(BOX / "data" / "processed" / "hust_curves.npz", allow_pickle=True)["n_cycles_stored"].astype(float)
add("Sec III-C: HUST short-lived cells", "Sec III-C", 20, (hl <= np.quantile(hl, .25)).sum(), "hust_curves.npz", tol=0, decimals=0)
add("Sec III-C: HUST threshold", "Sec III-C", 1609, np.quantile(hl, .25), "hust_curves.npz", tol=0.5, decimals=0)
y = (test.cycle_life < 550).to_numpy()
add("Sec III-C: pure batch-2 indicator, pooled AUC (not quoted; reference for '0.86-0.90')", "Sec III-C",
    np.nan, roc_auc_score(y, (test.batch == 2).to_numpy().astype(float)), "labels.csv",
    notes="The paper says 'A score that only recognises batch 2 reaches an AUC of 0.86-0.90'. A pure batch indicator gets this value; 0.86-0.90 is the batch-membership AUC of the N=10 detectors (see Sec V-A rows).")

# ------------------------------------------------------------------ Sec. V-A (confound, N = 10)
add("Sec V-A: supervised (all features) pooled AUC N=10", "Sec V-A", .87, r("logreg_SUPERVISED", 10, "test", "auc"), "results.csv auc")
for mdl in ["isolation_forest_dq", "lof_dq", "mahalanobis_dq"]:
    add(f"Sec V-A: {mdl} pooled AUC N=10 (paper range 0.84-0.87)", "Sec V-A", {"isolation_forest_dq": .86, "lof_dq": .87, "mahalanobis_dq": .84}[mdl],
        r(mdl, 10, "test", "auc"), "results.csv auc", notes="paper quotes the range 0.84-0.87")
c7 = log("step07_check_n10").split("N = 10, test set:")[1].split("N = 20")[0]
for mdl, p in [("isolation_forest_dq", .89), ("lof_dq", .90), ("mahalanobis_dq", .86)]:
    v = float(re.search(mdl + r"\s+\S+\s+\S+\s+\S+\s+([\d.]+)", c7).group(1))
    add(f"Sec V-A: {mdl} batch-membership AUC N=10 (paper range 0.86-0.90)", "Sec V-A", p, v, "step07 log")
for mdl, p in [("isolation_forest_dq", .28), ("lof_dq", .20), ("mahalanobis_dq", .20)]:
    add(f"Sec V-A: {mdl} batch-3 rank corr N=10 (paper range 0.20-0.28)", "Sec V-A", p, r(mdl, 10, "secondary_test", "rank_corr"), "results.csv rank_corr")
rc = {N: r("logreg_SUPERVISED", N, "test", "rank_corr_within") for N in [10, 20, 40, 60, 80, 100]}
add("Sec V-A: supervised test within-batch rho, min over N=40..100", "Sec V-A", .23, min(rc[n] for n in [40, 60, 80, 100]), "results.csv")
add("Sec V-A: supervised test within-batch rho, max over N=40..100", "Sec V-A", .40, max(rc[n] for n in [40, 60, 80, 100]), "results.csv")
add("Sec V-A: supervised test within-batch rho, N=10 ('at every N')", "Sec V-A", np.nan, rc[10], "results.csv",
    notes="paper: 'drops to 0.23-0.40 at every N'; outside that range at N=10 and N=20")
add("Sec V-A: supervised test within-batch rho, N=20 ('at every N')", "Sec V-A", np.nan, rc[20], "results.csv",
    notes="paper: 'drops to 0.23-0.40 at every N'; outside that range at N=10 and N=20")

# ------------------------------------------------------------------ Sec. IV-B
m = re.search(r"first 1: ([\d.]+)%, 2: ([\d.]+)%", log("step11_latent_drift"))
add("Sec IV-B: PC1 explained variance (%)", "Sec IV-B", 95.9, float(m.group(1)), "step11 log", tol=0.05, decimals=1)
add("Sec IV-B: PC2 explained variance (%)", "Sec IV-B", 4.0, float(m.group(2)) - float(m.group(1)), "step11 log (cumulative difference)", tol=0.15, decimals=1)
w18 = log("step18_why_drift")
m = re.search(r"Severson test, N=60\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s*\n", w18.split("How closely")[1])
add("Sec IV-B: Spearman(pca_drift, total drift size), Severson test N=60", "Sec IV-B", 1.00, float(m.group(3)), "step18 log (pca_drift vs full_size)")

# ------------------------------------------------------------------ Sec. V-B
m = re.search(r"N =  40: mean distance from centre  short-life = ([\d.]+)   long-life = ([\d.]+)", log("step05_feature_check"))
add("Sec V-B: mean distance from centre, long-lived (N=40)", "Sec V-B", 3.64, float(m.group(2)), "step05 log")
add("Sec V-B: mean distance from centre, short-lived (N=40)", "Sec V-B", 3.20, float(m.group(1)), "step05 log")

# ------------------------------------------------------------------ Sec. V-C
gaps = cmp2[(cmp2.split == "test") & cmp2.N.isin([40, 60]) & cmp2.model.isin(["isolation_forest", "lof", "mahalanobis", "capacity_slope"])]
add("Sec V-C: gap vs IF/LOF/Mahal/capacity, test N=40,60, min", "Sec V-C", .28, gaps.delta.min(), "comparisons_pca_drift.csv")
add("Sec V-C: gap vs IF/LOF/Mahal/capacity, test N=40,60, max", "Sec V-C", .39, gaps.delta.max(), "comparisons_pca_drift.csv")
ns = gaps[gaps.p_holm >= 0.05]
add("Sec V-C: number of those 8 gaps NOT significant after Holm", "Sec V-C", 1, len(ns), "comparisons_pca_drift.csv", tol=0, decimals=0,
    notes="; ".join(f"{a} N={b} p_holm={c:.3f}" for a, b, c in zip(ns.model, ns.N, ns.p_holm)))
q = cmp2[(cmp2.split == "test") & (cmp2.N == 60) & (cmp2.model == "mahalanobis")].p_holm.iloc[0]
add("Sec V-C: Mahalanobis N=60 p_Holm", "Sec V-C", .066, q, "comparisons_pca_drift.csv", tol=0.0005, decimals=3)
sup = cmp2[(cmp2.split == "test") & cmp2.N.isin([40, 60]) & (cmp2.model == "logreg_SUPERVISED")]
add("Sec V-C: gap vs supervised, test N=40/60 min", "Sec V-C", .16, sup.delta.min(), "comparisons_pca_drift.csv")
add("Sec V-C: gap vs supervised, test N=40/60 max", "Sec V-C", .22, sup.delta.max(), "comparisons_pca_drift.csv")
add("Sec V-C: gap vs supervised significant? (0 = no)", "Sec V-C", 0, float((sup.p_holm < .05).any()), "comparisons_pca_drift.csv", tol=0, decimals=0)
dq = cmp2[(cmp2.model == "dq_logvar") & cmp2.N.isin([40, 60, 100])]
add("Sec V-C: max |ours - drift formula| from N=40 (both splits)", "Sec V-C", .02, dq.delta.abs().max(), "comparisons_pca_drift.csv")
add("Sec V-C: IF batch3 N=60", "Sec V-C", .37, r("isolation_forest", 60, "secondary_test"), "results.csv")
l12 = log("step12_shape_labels").split("C. Label efficiency")[1].split("Batch 3:")[0]
m = re.search(r"\n\s*60\s+([\d.]+) \(\S+\)\s+([\d.]+) \(\S+\)\s+([\d.]+) \(\S+\)\s+([\d.]+) \(\S+\)\s+([\d.]+)", l12)
for i, (k, p) in enumerate(zip([6, 10, 20, 41], [.83, .89, .91, .97])):
    add(f"Sec V-C: label efficiency test N=60, k={k}", "Sec V-C", p, float(m.group(i + 1)), "step12 log")
add("Sec V-C: label-free comparison value test N=60 ('0.96 without labels')", "Sec V-C", .96, r("pca_drift", 60, "test"), "results.csv:pca_drift",
    notes=f"step12 table's own 'no labels' column is dq_logvar_point = {float(m.group(5)):.2f}")

# ------------------------------------------------------------------ Sec. V-D
add("Sec V-D: best TS on test N=40 (Holt cap)", "Abstract, Sec V-D", .81, tsv("holt[cap]", 40, "test"), "ts_models.csv")
best = ts[(ts.split == "test") & ts.N.isin([40, 60]) & ~ts.model.isin(["pca_drift", "dq_logvar"])].auc_rel.max()
add("Sec V-D: best TS on test at N=40/60 (any model)", "Abstract, Sec V-D", .81, best, "ts_models.csv")
sig = cts[(cts.split == "test") & cts.N.isin([40, 60]) & ~cts.model.isin(["dq_logvar"])]
n9 = sig.groupby("model").p_holm.min().lt(0.05).sum()
add("Sec V-D: model-input pairs significantly worse at 40 or 60 (of 14)", "Sec V-D", 9, n9, "comparisons_ts.csv", tol=0, decimals=0)
add("Sec V-D: DTW cap batch3 N=40", "Sec V-D", .81, tsv("dtw_knn[cap]", 40, "secondary_test"), "ts_models.csv")
add("Sec V-D: DTW cap batch3 N=60", "Sec V-D", .83, tsv("dtw_knn[cap]", 60, "secondary_test"), "ts_models.csv")
add("Sec V-D: ROCKET drift batch3 N=40", "Sec V-D", .85, tsv("rocket_SUPERVISED[drift]", 40, "secondary_test"), "ts_models.csv")
b3sig = cts[(cts.split == "secondary_test") & cts.model.isin(["dtw_knn[cap]", "rocket_SUPERVISED[drift]"]) & cts.N.isin([40, 60])]
add("Sec V-D: any batch-3 difference vs DTW-cap / ROCKET-drift significant (0 = none)", "Sec V-D", 0, float((b3sig.p_holm < .05).any()), "comparisons_ts.csv", tol=0, decimals=0)

# ------------------------------------------------------------------ Sec. V-F
w = w18.split("How closely")[0]


def wrow(setting):
    m = re.search(re.escape(setting) + r"\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)", w)
    return [float(m.group(i)) for i in range(1, 6)]   # share, shape, shift, full, pca


s = wrow("Severson test, N=60")
add("Sec V-F: Severson test N=60 shape only", "Sec V-F", .96, s[1], "step18 log")
add("Sec V-F: Severson test N=60 shift only", "Sec V-F", .95, s[2], "step18 log")
s = wrow("HUST charge1c, N=100")
add("Sec V-F: HUST N=100 shape only", "Sec V-F", .28, s[1], "step18 log")
add("Sec V-F: HUST N=100 shift only", "Sec V-F", .79, s[2], "step18 log")
add("Sec V-F: HUST N=100 full drift", "Sec V-F", .87, s[3], "step18 log")

# ------------------------------------------------------------------ Sec. V-G (alarms)


def al(setting, target, col):
    t = alarms[(alarms.setting == setting) & (alarms["target false-alarm (%)"] == target)]
    return t[col].iloc[0]


for setting, tgt, hits, fa, extra in [("HUST charge1c, N=150", 5, 14, 2, ("precision (%)", 88)),
                                      ("HUST charge1c, N=150", 10, 17, 6, None),
                                      ("Severson test, N=40", 10, 7, 1, None),
                                      ("Severson batch 3, N=60", 20, 1, None, None)]:
    add(f"Sec V-G: {setting} target {tgt}%: hits", "Sec V-G", hits, al(setting, tgt, "hits"), "alarms.csv", tol=0, decimals=0)
    if fa is not None:
        add(f"Sec V-G: {setting} target {tgt}%: false alarms", "Sec V-G", fa, al(setting, tgt, "false_alarms"), "alarms.csv", tol=0, decimals=0)
    if extra:
        add(f"Sec V-G: {setting} target {tgt}%: precision (%)", "Sec V-G", extra[1], al(setting, tgt, extra[0]), "alarms.csv", tol=0.5, decimals=0)
over = []
for s_ in alarms.setting.unique():
    for tgt in [5, 10, 20]:
        over.append(al(s_, tgt, "false-alarm rate (%)") - tgt)
add("Sec V-G: max (observed - target) false-alarm rate, pp ('never more than about one point')", "Sec V-G", 1, max(over), "alarms.csv", tol=0.5, decimals=0)

# ------------------------------------------------------------------ abstract ranges
ours_t = [r("pca_drift", N, "test") for N in [40, 60, 100]]
ours_v = [r("pca_drift", N, "secondary_test") for N in [40, 60, 100]]
add("Abstract: ours test from N=40, min", "Abstract, Sec V-C, Conclusion", .94, min(ours_t), "results.csv")
add("Abstract: ours test from N=40, max", "Abstract, Sec V-C, Conclusion", .96, max(ours_t), "results.csv")
add("Abstract: ours batch3 from N=40, min ('about 0.80'; Sec V-C '0.78-0.80')", "Abstract, Sec V-C", .78, min(ours_v), "results.csv")
add("Abstract: ours batch3 from N=40, max", "Abstract, Sec V-C", .80, max(ours_v), "results.csv")

out = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)
checked = out[out.paper_value.notna()]
print(f"{len(checked)} paper numbers checked: {checked.ok.sum()} reproduce, {(~checked.ok).sum()} do not")
if (~checked.ok).any():
    print(checked[~checked.ok][["item", "paper_value", "reproduced_rounded", "source"]].to_string(index=False))
for _, x in out[out.paper_value.isna()].iterrows():
    print(f"[info] {x['item']}: {x.reproduced_value:.3f}  {x.notes}")

# ------------------------------------------------------------------ files: sandbox vs existing
frows = []
for f in sorted(R.glob("*.csv")):
    old = ROOT / "results" / f.name
    if not old.exists():
        frows.append({"file": f"results/{f.name}", "status": "no existing copy"})
        continue
    a, b = pd.read_csv(f), pd.read_csv(old)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        frows.append({"file": f"results/{f.name}", "status": f"shape differs {a.shape} vs {b.shape}"})
        continue
    num = a.select_dtypes("number").columns
    d = (a[num] - b[num]).abs().max().max() if len(num) else 0.0
    same_txt = a.drop(columns=num).astype(str).equals(b.drop(columns=num).astype(str))
    frows.append({"file": f"results/{f.name}", "status": "identical" if d == 0 and same_txt else "differs",
                  "max_abs_numeric_diff": d, "text_columns_identical": same_txt})
for name in ["labels.csv", "features.csv"]:
    if not (ROOT / "data/processed" / name).exists():      # clean checkout: not created yet
        frows.append({"file": f"data/processed/{name}", "status": "no existing copy"})
        continue
    a, b = pd.read_csv(BOX / "data/processed" / name), pd.read_csv(ROOT / "data/processed" / name)
    frows.append({"file": f"data/processed/{name}", "status": "identical" if a.equals(b) else "differs"})
for name in ["qv_curves.npz", "dq_curves.npz", "hust_curves.npz", "hust_capacity.npz"]:
    if not (ROOT / "data/processed" / name).exists():      # e.g. hust_capacity.npz is cached later in run_all.sh
        frows.append({"file": f"data/processed/{name}", "status": "no existing copy"})
        continue
    a, b = np.load(BOX / "data/processed" / name, allow_pickle=True), np.load(ROOT / "data/processed" / name, allow_pickle=True)
    diffs = []
    for k in b.files:
        x, y_ = a[k], b[k]
        if x.dtype.kind in "fc":
            diffs.append(float(np.nanmax(np.abs(x - y_))) if x.shape == y_.shape else np.inf)
        else:
            diffs.append(0.0 if np.array_equal(x, y_) else np.inf)
    frows.append({"file": f"data/processed/{name}", "status": "identical" if max(diffs) == 0 else "differs",
                  "max_abs_numeric_diff": max(diffs)})
pd.DataFrame(frows).to_csv(OUT_FILES, index=False)
print(pd.DataFrame(frows).to_string(index=False))
print(f"\nSaved {OUT}\nSaved {OUT_FILES}")
