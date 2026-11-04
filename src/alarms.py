"""Step 19: turn our model's scores into yes/no alarms with a controlled false-alarm rate (conformal).

Conformal anomaly detection. Take a calibration set of cells known to be NORMAL (not short-lived),
never the cells being tested. For a new cell with score s, its conformal p-value is

    p = (1 + #{normal calibration cells with score >= s}) / (n_cal + 1)

and we raise an alarm when p <= alpha. If new normal cells are exchangeable with the calibration
cells, a normal cell is falsely flagged with probability at most alpha. The guarantee needs the
calibration and test cells to come from the same conditions, so we also check what happens when
they don't (Severson batch 3).

  Severson  calibration = normal training cells (batches 1 + 2), scores = pca_drift (PCA fit on the
            training cells, as in Step 11). Tested on the test set (same batches) and batch 3.
            Normal = not in the bottom 25% of its own batch.
  HUST      the same 5 folds as hust_score.py: calibrate on the normal cells of 4 folds, test on
            the 5th; results added up over the 5 folds. Scores = cross-fitted pca_drift, charge1c.
            Normal = not in the bottom 25% of HUST lifetimes.

Labels are used only to pick the normal calibration cells and to count hits afterwards.

Run from the project root:
    python src/alarms.py
Outputs:
    results/alarms.csv, results/alarms.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

from evaluate import load_labels
from hust_score import CURVES as HUST_CURVES, FOLDS, SEED, all_scores, fill_edges, load_capacity

ROOT = Path(__file__).resolve().parents[1]
SEV_CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
OUT = ROOT / "results" / "alarms.csv"
FIGURE = ROOT / "results" / "alarms.png"
REF, K = 10, 5
ALPHAS = [0.05, 0.10, 0.20]
ALPHA_GRID = np.round(np.arange(0.02, 0.41, 0.02), 2)


def p_values(cal, test):
    cal = np.sort(cal)
    n_ge = len(cal) - np.searchsorted(cal, test, side="left")    # calibration scores >= test score
    return (1 + n_ge) / (len(cal) + 1)


def counts(p, short, alpha):
    flag = p <= alpha
    tp, fp = int((flag & short).sum()), int((flag & ~short).sum())
    fn, tn = int((~flag & short).sum()), int((~flag & ~short).sum())
    return {"flagged": tp + fp, "hits": tp, "misses": fn, "false_alarms": fp,
            "caught (%)": 100 * tp / max(1, tp + fn),
            "false-alarm rate (%)": 100 * fp / max(1, fp + tn),
            "precision (%)": 100 * tp / max(1, tp + fp) if tp + fp else np.nan}


def main():
    settings = {}    # name -> (p-values for test cells, short-life labels of those cells)

    # ---- Severson
    sev = np.load(SEV_CURVES, allow_pickle=True)
    Q = sev["Q"].astype(float)
    dQ = Q - Q[:, REF - 1:REF, :]
    lab = load_labels().set_index("cell_id").loc[sev["cell_ids"]]
    split, short = lab["split"].to_numpy(), lab["short_rel"].to_numpy().astype(bool)
    W = PCA(n_components=K, random_state=0).fit(dQ[split == "train", REF:, :].reshape(-1, dQ.shape[2])).components_
    for N in [40, 60, 100]:
        s = np.log10(np.linalg.norm(dQ[:, N - 1, :] @ W.T, axis=1) + 1e-12)
        cal = s[(split == "train") & ~short]
        for sp, nm in [("test", "Severson test"), ("secondary_test", "Severson batch 3")]:
            m = split == sp
            settings[f"{nm}, N={N}"] = (p_values(cal, s[m]), short[m])

    # ---- HUST (cross-fitted)
    hu = np.load(HUST_CURVES, allow_pickle=True)
    life = hu["n_cycles_stored"].astype(float)
    short_h = life <= np.quantile(life, 0.25)
    sc = all_scores(fill_edges(hu["Q_charge1c"].astype(float)), load_capacity(hu["cell_ids"]))
    folds = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(np.arange(len(life))))
    for N in [100, 150, 200]:
        s = sc[N]["pca_drift"]
        p = np.empty(len(s))
        for tr, te in folds:
            p[te] = p_values(s[tr][~short_h[tr]], s[te])
        settings[f"HUST charge1c, N={N}"] = (p, short_h)

    # ---- tables
    rows = []
    for name, (p, y) in settings.items():
        for a in ALPHAS:
            rows.append({"setting": name, "target false-alarm (%)": int(100 * a), **counts(p, y, a)})
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 220)
    print("Alarms from our model (pca_drift) with a conformal threshold")
    print("'caught' = share of short-lived cells flagged; the false-alarm rate should stay at or below the target\n")
    for name in settings:
        t = res[res.setting == name].drop(columns="setting").set_index("target false-alarm (%)")
        n_short, n = int(settings[name][1].sum()), len(settings[name][1])
        print(f"{name}   ({n} cells, {n_short} short-lived)")
        print(t.round(0).to_string())
        print()

    # ---- figure: observed false alarms and share caught, across target levels
    show = ["Severson test, N=60", "Severson batch 3, N=60", "HUST charge1c, N=100", "HUST charge1c, N=150"]
    show = [s for s in show if s in settings]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for name in show:
        p, y = settings[name]
        fa = [counts(p, y, a)["false-alarm rate (%)"] for a in ALPHA_GRID]
        caught = [counts(p, y, a)["caught (%)"] for a in ALPHA_GRID]
        axes[0].plot(100 * ALPHA_GRID, fa, marker="o", ms=3, label=name)
        axes[1].plot(100 * ALPHA_GRID, caught, marker="o", ms=3, label=name)
    axes[0].plot([0, 40], [0, 40], color="grey", ls="--", lw=1, label="target (guarantee)")
    axes[0].set(title="False alarms: observed vs target", xlabel="Target false-alarm rate (%)",
                ylabel="Observed false-alarm rate (%)", xlim=(0, 41), ylim=(0, 60))
    axes[1].set(title="Short-lived cells caught", xlabel="Target false-alarm rate (%)",
                ylabel="Caught (%)", xlim=(0, 41), ylim=(0, 102))
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    print(f"Saved {OUT}\nSaved {FIGURE}")


if __name__ == "__main__":
    main()
    