"""Paper names for every code name (R11, R20, R24). Tables, figures and macros use ONLY these."""

METHOD = {
    # ours and the formula
    "pca_drift": "PCA drift (ours)",
    "dq_logvar": "Drift formula [1]",
    "dq_logvar_point": "Drift formula [1], 200-pt grid",
    "dq_logvar_smooth": "Drift formula, smoothed trend",
    "pca_drift_white": "PCA drift, whitened",
    "pca_resid": "PCA residual",
    "pc3_signed": "PC3, signed (weakly sup.)",
    "pca_lr_SUPERVISED": "Logistic regr. on PCA code (sup.)",
    # baselines
    "capacity_slope": "Capacity fade",
    "isolation_forest": "Isolation Forest",
    "lof": "LOF",
    "mahalanobis": "Mahalanobis",
    "logreg_SUPERVISED": "Logistic regr. (sup.)",
    "isolation_forest_dq": "Isolation Forest, drift stats",
    "lof_dq": "LOF, drift stats",
    "mahalanobis_dq": "Mahalanobis, drift stats",
    "logreg_SUPERVISED_dq": "Logistic regr., drift stats (sup.)",
    # time-series models
    "arima": "ARIMA",
    "holt": "Holt smoothing",
    "kalman": "Kalman filter",
    "cusum": "CUSUM",
    "dtw_knn": "DTW $k$-NN",
    "lstm_ae": "LSTM autoencoder",
    "rocket_SUPERVISED": "ROCKET (sup.)",
    # drift decomposition (Sec. V-F / E5)
    "shape_only": "Shape only (drift formula)",
    "shift_only": "Uniform shift, signed",
    "full_size": "Full drift size",
    "l2_norm": "Drift norm $\\|\\Delta Q_N\\|_2$",
    "log_l2_norm": "log drift norm",
    "shift_abs": "Uniform shift, magnitude",
    "pc1_abs": "PC1 only, $|z_1|$",
    "pc2_abs": "PC2 only, $|z_2|$",
    "pc12_norm": "PC1 and PC2, $\\|(z_1, z_2)\\|$",
    # Severson elastic net (E4)
    "severson_variance": "Severson variance (sup.)",
    "severson_discharge": "Severson discharge (sup.)",
    "severson_full": "Severson full (sup.)",
    # pure references
    "batch2_indicator": "Batch-2 indicator",
}

INPUT = {"cap": "capacity", "drift": "drift"}

SPLIT = {"train": "Training", "test": "Test", "validation": "Validation", "hust": "HUST"}
SPLIT_LONG = {"train": "Training cells", "test": "Test set (batches 1--2)",
              "validation": "Validation set (batch 3)", "hust": "HUST (external)"}

CURVE = {"charge1c": "1C charge segment", "dis_stage3": "Last discharge stage", "charge5c": "5C charge segment"}

FEATURE = {
    "dq_logvar": r"$\Delta Q$ log-variance", "dq_logmin": r"$\Delta Q$ log-minimum", "dq_mean": r"$\Delta Q$ mean",
    "dq_skew": r"$\Delta Q$ skewness", "dq_kurt": r"$\Delta Q$ kurtosis",
    "qd_slope": "Capacity-fade slope", "qd_intercept": "Capacity-fade intercept",
    "qd_cycle2": "Capacity at cycle 2", "qd_max_minus_c2": "Max capacity minus cycle 2",
    "ir_cycle2": "Internal resistance, cycle 2", "ir_min": "Minimum internal resistance",
    "ir_change": "Internal-resistance change", "chargetime_first5": "Charge time, first 5 cycles",
    "tavg_mean": "Mean temperature", "tmax_max": "Maximum temperature",
}


def method(code):
    """'holt[cap]' -> 'Holt smoothing, capacity'; plain codes via METHOD."""
    if "[" in code:
        base, inp = code[:-1].split("[")
        return f"{METHOD.get(base, base)}, {INPUT.get(inp, inp)}"
    return METHOD.get(code, code)
