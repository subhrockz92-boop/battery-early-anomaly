"""Phase 1.3: write paper/numbers.tex, one \\newcommand per result number quoted in the paper TEXT
(abstract, sections, discussion, conclusion), from the registry CSVs only.

Each macro is either a registry reference (fmt.R(...), optionally aggregated with min / max / ...)
or a small derived quantity (a function of registry values, defined in DERIVED below).
check_numbers.py re-reads the CSVs and recomputes every macro.

The current SPEC covers every result number in the interim-v2 text (source: R00_v2). Phase-2
experiments append their own macros; Phase 3 replaces the numbers in the .tex with these macros.

Run from the project root:   python revision/make_numbers.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fmt import FORMATS, R, dump, value  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "numbers.tex"
C = "R00_v2"
TS = [f"{m}[{i}]" for m in ["arima", "holt", "kalman", "cusum", "dtw_knn", "lstm_ae", "rocket_SUPERVISED"]
      for i in ["cap", "drift"]]
DET_DQ = ["isolation_forest_dq", "lof_dq", "mahalanobis_dq"]
DET = ["isolation_forest", "lof", "mahalanobis", "capacity_slope"]
SEV = dict(dataset="severson")
HU = dict(dataset="hust", split="hust")


def auc(**q):
    return R(C, metric="auc_batchsafe", fmt="num2", **q)


# ------------------------------------------------------------------ derived quantities
def d_hust_life_ratio(v):
    return v(R(C, method="label", metric="median_life", **HU)) / v(R(C, method="label", metric="median_life", dataset="severson", split=""))


def d_hust_n_pass(v):
    lo = v(R(C, field="ci_low", method="pca_drift", metric="auc_H1", key="charge1c", N=100, **HU))
    q = dict(metric="delta_auc_vs_ours", N=100, **HU)
    h2lo = v(R(C, field="ci_low", method="dq_logvar", key="charge1c H2", **q))
    h2hi = v(R(C, field="ci_high", method="dq_logvar", key="charge1c H2", **q))
    ok = [lo > 0.5, h2lo >= -0.1 and h2hi <= 0.1]
    for m, h in [("isolation_forest", "H3"), ("capacity_slope", "H4")]:
        ok.append(v(R(C, method=m, key=f"charge1c {h}", **q)) > 0 and v(R(C, field="p_holm", method=m, key=f"charge1c {h}", **q)) < 0.05)
    ok.append(v(R(C, method="pca_drift", metric="first_N_auc_ge_0.8", key="charge1c", **HU)) <= 200)
    return float(sum(ok))


def d_n_ts_sig_worse(v):
    n = 0
    for m in TS:
        p = min(v(R(C, field="p_holm", method=m, metric="delta_auc_vs_ours", split="test", N=N)) for N in [40, 60])
        n += p < 0.05
    return float(n)


def d_n_det_not_sig(v):
    return float(sum(v(R(C, field="p_holm", method=m, metric="delta_auc_vs_ours", split="test", N=N)) >= 0.05
                     for m in DET for N in [40, 60]))


def d_alarm_max_excess(v):
    worst = -1e9
    for ds, sp, Ns in [("severson", "test", [40, 60, 100]), ("severson", "validation", [40, 60, 100]), ("hust", "hust", [100, 150, 200])]:
        for N in Ns:
            for a in [0.05, 0.10, 0.20]:
                fa = v(R(C, method="pca_drift", metric="alarm_false_pct", dataset=ds, split=sp, N=N, key=f"alpha={a:.2f}"))
                worst = max(worst, fa - 100 * a)
    return worst


def d_ci_halfwidth(v):
    hw = []
    for sp in ["test", "validation"]:
        for N in [40, 60, 100]:
            q = dict(method="pca_drift", metric="auc_batchsafe", split=sp, N=N)
            hw.append((v(R(C, field="ci_high", **q)) - v(R(C, field="ci_low", **q))) / 2)
    return float(sorted(hw)[len(hw) // 2])


DERIVED = {"hust_life_ratio": (d_hust_life_ratio, "fmt1"), "hust_n_pass": (d_hust_n_pass, "int"),
           "n_ts_sig_worse": (d_n_ts_sig_worse, "int"), "n_det_not_sig": (d_n_det_not_sig, "int"),
           "alarm_max_excess": (d_alarm_max_excess, "fmt1"), "ci_halfwidth": (d_ci_halfwidth, "num2")}
FORMATS["fmt1"] = lambda x: f"{x:.1f}"


def D(name):
    return {"derived": name, "fmt": DERIVED[name][1]}


# ------------------------------------------------------------------ the macros (name, spec, where it is used)
SPEC = [
    # --- data and labels (Sec. III)
    ("nSevMinLife", R(C, fmt="int", method="label", metric="min_life", split=""), "III-A lifetimes range"),
    ("nSevMaxLife", R(C, fmt="int", method="label", metric="max_life", split=""), "III-A"),
    ("nTrainCells", R(C, fmt="int", method="label", metric="n_cells", split="train", key="all batches"), "III-A"),
    ("nTestCells", R(C, fmt="int", method="label", metric="n_cells", split="test", key="all batches"), "III-A"),
    ("nValCells", R(C, fmt="int", method="label", metric="n_cells", split="validation", key="all batches"), "III-A"),
    ("nHustMinLife", R(C, fmt="int", method="label", metric="min_life", **HU), "III-A"),
    ("nHustMaxLife", R(C, fmt="int", method="label", metric="max_life", **HU), "III-A"),
    ("nHustMedianLife", R(C, fmt="int", method="label", metric="median_life", **HU), "III-A"),
    ("nTestBTwoShortFiveFifty", R(C, fmt="int", method="label", metric="n_life_lt_550", split="test", key="batch 2"), "III-C"),
    ("nTestBTwo", R(C, fmt="int", method="label", metric="n_cells", split="test", key="batch 2"), "III-C"),
    ("nTestBOneShortFiveFifty", R(C, fmt="int", method="label", metric="n_life_lt_550", split="test", key="batch 1"), "III-C"),
    ("nTestBOne", R(C, fmt="int", method="label", metric="n_cells", split="test", key="batch 1"), "III-C"),
    ("aucBatchIndicator", R(C, fmt="num2", method="batch2_indicator", metric="auc_pooled_550", split="test"), "III-C (v2 text quotes 0.86-0.90; see CLAIMS)"),
    ("thrBatchOne", R(C, fmt="int", method="label", metric="threshold_cycles", split="", key="batch 1"), "III-C"),
    ("thrBatchTwo", R(C, fmt="int", method="label", metric="threshold_cycles", split="", key="batch 2"), "III-C"),
    ("thrBatchThree", R(C, fmt="int", method="label", metric="threshold_cycles", split="", key="batch 3"), "III-C"),
    ("nHustShort", R(C, fmt="int", method="label", metric="n_pos", **HU), "III-C"),
    ("thrHust", R(C, fmt="int", method="label", metric="threshold_cycles", **HU), "III-C"),
    # --- method (Sec. IV)
    ("pctPCOne", R(C, fmt="pct1", method="pca_drift", metric="explained_variance_ratio", split="train", key="PC1"), "IV-B"),
    ("pctPCTwo", R(C, fmt="pct1", method="pca_drift", metric="explained_variance_ratio", split="train", key="PC2"), "IV-B"),
    ("rhoOursNormMin", R(C, fmt="num2", agg="min", method="pca_drift", metric="spearman_vs_l2norm", split=["test", "validation"], N=[40, 60, 100]), "IV-B 'Spearman 1.00'"),
    # --- Sec. V-A confound
    ("aucSupPooledTen", R(C, fmt="num2", method="logreg_SUPERVISED", metric="auc_pooled_550", split="test", N=10), "V-A"),
    ("aucDetPooledTenMin", R(C, fmt="num2", agg="min", method=DET_DQ, metric="auc_pooled_550", split="test", N=10), "V-A"),
    ("aucDetPooledTenMax", R(C, fmt="num2", agg="max", method=DET_DQ, metric="auc_pooled_550", split="test", N=10), "V-A"),
    ("aucDetMemberTenMin", R(C, fmt="num2", agg="min", method=DET_DQ, metric="auc_batch2_membership", split="test", N=10), "V-A, III-C"),
    ("aucDetMemberTenMax", R(C, fmt="num2", agg="max", method=DET_DQ, metric="auc_batch2_membership", split="test", N=10), "V-A, III-C"),
    ("rhoDetValTenMin", R(C, fmt="num2", agg="min", method=DET_DQ, metric="rho_within", split="validation", N=10), "V-A"),
    ("rhoDetValTenMax", R(C, fmt="num2", agg="max", method=DET_DQ, metric="rho_within", split="validation", N=10), "V-A"),
    ("rhoSupTestMin", R(C, fmt="num2", agg="min", method="logreg_SUPERVISED", metric="rho_within", split="test", N=[40, 60, 100]), "V-A (v2: 'at every N')"),
    ("rhoSupTestMax", R(C, fmt="num2", agg="max", method="logreg_SUPERVISED", metric="rho_within", split="test", N=[40, 60, 100]), "V-A"),
    # --- Sec. V-B
    ("distLongForty", R(C, fmt="num2", method="15 standardised features", metric="mean_distance_from_centre", split="train", N=40, key="long_550"), "V-B"),
    ("distShortForty", R(C, fmt="num2", method="15 standardised features", metric="mean_distance_from_centre", split="train", N=40, key="short_550"), "V-B"),
    # --- Sec. V-C (and abstract / conclusion)
    ("aucOursTestMinFromForty", auc(agg="min", method="pca_drift", split="test", N=[40, 60, 100]), "abstract, V-C, IX"),
    ("aucOursTestMaxFromForty", auc(agg="max", method="pca_drift", split="test", N=[40, 60, 100]), "abstract, V-C, IX"),
    ("aucOursValMinFromForty", auc(agg="min", method="pca_drift", split="validation", N=[40, 60, 100]), "abstract, V-C"),
    ("aucOursValMaxFromForty", auc(agg="max", method="pca_drift", split="validation", N=[40, 60, 100]), "abstract, V-C"),
    ("aucOursTestForty", auc(method="pca_drift", split="test", N=40), "V-D"),
    ("aucOursTestSixty", auc(method="pca_drift", split="test", N=60), "V-C"),
    ("diffOursFormulaMaxAbs", R(C, fmt="num2", agg="absmax", method="dq_logvar", metric="delta_auc_vs_ours", split=["test", "validation"], N=[40, 60, 100]), "V-C 'within +-0.02'"),
    ("gapDetMin", R(C, fmt="num2", agg="min", method=DET, metric="delta_auc_vs_ours", split="test", N=[40, 60]), "V-C"),
    ("gapDetMax", R(C, fmt="num2", agg="max", method=DET, metric="delta_auc_vs_ours", split="test", N=[40, 60]), "V-C"),
    ("nDetNotSig", D("n_det_not_sig"), "V-C (v2: 'all ... except Mahalanobis at 60')"),
    ("pHolmMahalSixty", R(C, fmt="p", field="p_holm", method="mahalanobis", metric="delta_auc_vs_ours", split="test", N=60), "V-C"),
    ("gapSupMin", R(C, fmt="num2", agg="min", method="logreg_SUPERVISED", metric="delta_auc_vs_ours", split="test", N=[40, 60]), "V-C"),
    ("gapSupMax", R(C, fmt="num2", agg="max", method="logreg_SUPERVISED", metric="delta_auc_vs_ours", split="test", N=[40, 60]), "V-C"),
    ("aucLabelSix", R(C, fmt="num2", method="pca_lr_SUPERVISED", metric="auc_batchsafe_mean_draws", split="test", N=60, key="k=6"), "V-C"),
    ("aucLabelTen", R(C, fmt="num2", method="pca_lr_SUPERVISED", metric="auc_batchsafe_mean_draws", split="test", N=60, key="k=10"), "V-C"),
    ("aucLabelTwenty", R(C, fmt="num2", method="pca_lr_SUPERVISED", metric="auc_batchsafe_mean_draws", split="test", N=60, key="k=20"), "V-C"),
    ("aucLabelAll", R(C, fmt="num2", method="pca_lr_SUPERVISED", metric="auc_batchsafe_mean_draws", split="test", N=60, key="k=41"), "V-C"),
    ("aucIFValSixty", auc(method="isolation_forest", split="validation", N=60), "V-C"),
    # --- Sec. V-D
    ("aucHoltCapTestForty", auc(method="holt[cap]", split="test", N=40), "abstract, V-D"),
    ("aucBestTsTest", auc(agg="max", method=TS, split="test", N=[40, 60]), "abstract, V-D"),
    ("nTsSigWorse", D("n_ts_sig_worse"), "V-D 'nine of the 14'"),
    ("aucDtwCapValMin", auc(agg="min", method="dtw_knn[cap]", split="validation", N=[40, 60]), "V-D"),
    ("aucDtwCapValMax", auc(agg="max", method="dtw_knn[cap]", split="validation", N=[40, 60]), "V-D"),
    ("aucRocketDriftValForty", auc(method="rocket_SUPERVISED[drift]", split="validation", N=40), "V-D"),
    # --- Sec. V-E HUST (pre-registered)
    ("aucHustOursHundred", R(C, fmt="num2", method="pca_drift", metric="auc", key="charge1c", N=100, **HU), "abstract, V-E"),
    ("aucHustOursOneFifty", R(C, fmt="num2", method="pca_drift", metric="auc", key="charge1c", N=150, **HU), "V-E"),
    ("nHustPass", D("hust_n_pass"), "abstract, V-E 'four of five'"),
    ("aucHustFormulaMin", R(C, fmt="num2", agg="min", method="dq_logvar", metric="auc", key="charge1c", **HU), "V-E"),
    ("aucHustFormulaMax", R(C, fmt="num2", agg="max", method="dq_logvar", metric="auc", key="charge1c", **HU), "V-E"),
    ("aucHustOursEarlyMin", R(C, fmt="num2", agg="min", method="pca_drift", metric="auc", key="charge1c", N=[20, 30, 50], **HU), "V-E"),
    ("aucHustOursEarlyMax", R(C, fmt="num2", agg="max", method="pca_drift", metric="auc", key="charge1c", N=[20, 30, 50], **HU), "V-E"),
    ("ratioHustLife", D("hust_life_ratio"), "V-E '2.3 times longer'"),
    ("aucHustSecondaryHundred", R(C, fmt="num2", method="pca_drift", metric="auc", key="dis_stage3", N=100, **HU), "V-E"),
    ("aucHustRejectedMin", R(C, fmt="num2", agg="min", method="pca_drift", metric="auc", key="charge5c", **HU), "V-E"),
    ("aucHustRejectedMax", R(C, fmt="num2", agg="max", method="pca_drift", metric="auc", key="charge5c", **HU), "V-E"),
    # --- Sec. V-F (exploratory)
    ("aucShapeTestSixty", auc(method="shape_only", split="test", N=60), "V-F"),
    ("aucShiftTestSixty", auc(method="shift_only", split="test", N=60), "V-F"),
    ("aucHustShapeHundred", R(C, fmt="num2", method="shape_only", metric="auc", key="charge1c", N=100, **HU), "V-F"),
    ("aucHustShiftHundred", R(C, fmt="num2", method="shift_only", metric="auc", key="charge1c", N=100, **HU), "V-F"),
    ("aucHustFullHundred", R(C, fmt="num2", method="full_size", metric="auc", key="charge1c", N=100, **HU), "V-F"),
    # --- Sec. V-G alarms
    ("nAlarmHustFiveHits", R(C, fmt="int", method="pca_drift", metric="alarm_hits", dataset="hust", split="hust", N=150, key="alpha=0.05"), "V-G"),
    ("nAlarmHustShort", R(C, fmt="int", method="pca_drift", metric="alarm_n_short", dataset="hust", split="hust", N=150, key="alpha=0.05"), "V-G"),
    ("nAlarmHustFiveFalse", R(C, fmt="int", method="pca_drift", metric="alarm_false", dataset="hust", split="hust", N=150, key="alpha=0.05"), "V-G"),
    ("nAlarmHustNormal", R(C, fmt="int", method="pca_drift", metric="alarm_n_normal", dataset="hust", split="hust", N=150, key="alpha=0.05"), "V-G"),
    ("pctAlarmHustFivePrecision", R(C, fmt="pct0", method="pca_drift", metric="alarm_precision_pct", dataset="hust", split="hust", N=150, key="alpha=0.05"), "V-G"),
    ("nAlarmHustTenHits", R(C, fmt="int", method="pca_drift", metric="alarm_hits", dataset="hust", split="hust", N=150, key="alpha=0.10"), "V-G"),
    ("nAlarmHustTenFalse", R(C, fmt="int", method="pca_drift", metric="alarm_false", dataset="hust", split="hust", N=150, key="alpha=0.10"), "V-G"),
    ("nAlarmTestTenHits", R(C, fmt="int", method="pca_drift", metric="alarm_hits", split="test", N=40, key="alpha=0.10", **SEV), "V-G"),
    ("nAlarmTestShort", R(C, fmt="int", method="pca_drift", metric="alarm_n_short", split="test", N=40, key="alpha=0.10", **SEV), "V-G"),
    ("nAlarmTestTenFalse", R(C, fmt="int", method="pca_drift", metric="alarm_false", split="test", N=40, key="alpha=0.10", **SEV), "V-G"),
    ("nAlarmValTwentyHits", R(C, fmt="int", method="pca_drift", metric="alarm_hits", split="validation", N=60, key="alpha=0.20", **SEV), "V-G, abstract (R25)"),
    ("nAlarmValShort", R(C, fmt="int", method="pca_drift", metric="alarm_n_short", split="validation", N=60, key="alpha=0.20", **SEV), "V-G"),
    ("ppAlarmMaxExcess", D("alarm_max_excess"), "V-G 'never exceeded the target by more than about one point'"),
    ("nCalSeverson", R(C, fmt="int", method="pca_drift", metric="n_calibration_max", split="test", N=40, **SEV), "V-G (R25)"),
    ("nCalHustMin", R(C, fmt="int", method="pca_drift", metric="n_calibration_min", dataset="hust", split="hust", N=150), "V-G (R25)"),
    ("nCalHustMax", R(C, fmt="int", method="pca_drift", metric="n_calibration_max", dataset="hust", split="hust", N=150), "V-G (R25)"),
    # --- Sec. VII
    ("ciHalfWidthOurs", D("ci_halfwidth"), "VII 'intervals about +-0.15'"),
]


def compute(spec):
    if "derived" in spec:
        f, _ = DERIVED[spec["derived"]]
        return FORMATS[spec["fmt"]](f(value))
    return FORMATS[spec["fmt"]](value(spec))


def main():
    seen = set()
    lines = ["% GENERATED by revision/make_numbers.py from results/revision/*.csv -- do not edit by hand.",
             "% \\input{numbers} in the preamble. \\rv{} marks generated values in tables (identity).",
             "\\providecommand{\\rv}[1]{#1}"]
    manifest = []
    for name, spec, where in SPEC:
        assert re.fullmatch(r"[A-Za-z]+", name), f"macro names must be letters only: {name}"
        assert name not in seen, f"duplicate macro {name}"
        seen.add(name)
        txt = compute(spec)
        lines.append(f"\\newcommand{{\\{name}}}{{{txt}}} % {where}")
        manifest.append({"macro": name, "text": txt, "spec": spec, "where": where})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    dump(manifest, OUT.with_suffix(".manifest.json"))
    print(f"Saved {OUT} ({len(manifest)} macros)")


if __name__ == "__main__":
    main()
