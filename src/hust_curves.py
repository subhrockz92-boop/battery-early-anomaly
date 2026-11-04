"""Step 15c: build the three candidate HUST curves and check their data quality.

Our method compares each cell with its own cycle 10, so it needs a curve measured the same way in
every cycle. For every cell and cycles 1..200 this builds three candidates, each as capacity Q on a
fixed voltage grid V (200 points), like Severson's Qdlin:

  charge5c    5C constant-current charge, 0 -> 80% SOC. Identical protocol for every cell.
              Q = charged capacity (the Capacity column counts up here).
  charge1c    the 1C constant-current part of the CC-CV charge, 80% SOC -> 3.6 V (the constant-
              voltage hold at 3.6 V is excluded). Identical for every cell; used by Ma et al.
  dis_stage3  last discharge stage, down to the 2.0 V cutoff.
              Q = discharged capacity since the start of discharge (Capacity counts down here).

Each segment is made monotone in voltage with isotonic regression (this removes measurement noise
without throwing points away). Quality report per candidate: points per cycle, voltage noise removed
(mV), share of cycles that cover the whole voltage grid, and the C-rate used.
Figure: drift Q_k(V) - Q_10(V) at cycles 20, 50, 100, 200 for 3 RANDOMLY chosen cells, labelled by
id only. Nothing here uses lifetimes, so the choice of curve is made blind to the outcome.

Run from the project root:
    python src/hust_curves.py
Outputs:
    data/processed/hust_curves.npz   Q arrays (77 cells, 200 cycles, 200 points) for each candidate
    results/hust_curve_quality.png
"""
import gc
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
HUST = ROOT / "data" / "hust"
OUT = ROOT / "data" / "processed" / "hust_curves.npz"
FIGURE = ROOT / "results" / "hust_curve_quality.png"
MAX_CYCLE, POINTS, REF = 200, 200, 10
NOMINAL_MAH = 1100.0
CANDIDATES = ["charge5c", "charge1c", "dis_stage3"]


def cell_files():
    return sorted(p for p in HUST.rglob("*.pkl")
                  if "__MACOSX" not in p.parts and not p.name.startswith("._"))


def segment(d, which):
    """(V, Q, C-rate) of one candidate segment of one cycle's table, V in measurement order."""
    if which == "charge5c":
        g = d[d["Status"] == "Constant current charge"]
        V, Q = g["Voltage (V)"].to_numpy(), g["Capacity (mAh)"].to_numpy()
    elif which == "charge1c":
        g = d[d["Status"] == "Constant current-constant voltage charge"]
        I = g["Current (mA)"].to_numpy()
        cc = I > 0.9 * np.median(I[: max(3, len(I) // 4)])         # still at the 1C current
        stop = np.argmin(cc) if not cc.all() else len(cc)          # first row of the CV hold
        g = g.iloc[:stop]
        V, Q = g["Voltage (V)"].to_numpy(), g["Capacity (mAh)"].to_numpy()
    else:
        start = d.loc[d["Status"] == "Constant current discharge_0", "Capacity (mAh)"]
        g = d[d["Status"] == "Constant current discharge_3"]
        top = start.iloc[0] if len(start) else np.nan
        V, Q = g["Voltage (V)"].to_numpy(), top - g["Capacity (mAh)"].to_numpy()
    rate = abs(g["Current (mA)"].mean()) / NOMINAL_MAH if len(g) else np.nan
    return V, Q, rate


def monotone(V, Q, increasing):
    """Make voltage monotone in time with isotonic regression (removes measurement noise without
    throwing points away), merge equal voltages, and return (V ascending, Q, noise in mV)."""
    if len(V) < 4:
        return np.array([]), np.array([]), np.nan
    Vf = IsotonicRegression(increasing=increasing).fit_transform(np.arange(len(V)), V)
    noise = 1000 * np.sqrt(np.mean((V - Vf) ** 2))
    u, inv = np.unique(Vf, return_inverse=True)
    Qm = np.bincount(inv, weights=Q) / np.bincount(inv)
    return u, Qm, noise


def main():
    files = cell_files()
    print(f"{len(files)} cell files; reading cycles 1..{MAX_CYCLE} of each")
    raw = {c: {} for c in CANDIDATES}        # raw[cand][(cell_index, cycle)] = (V, Q)
    stats = {c: {"points": [], "noise": [], "rates": []} for c in CANDIDATES}
    ids, lives = [], []
    for i, f in enumerate(files):
        with open(f, "rb") as fh:
            obj = pickle.load(fh)
        name = next(iter(obj))
        cell = obj[name]
        ids.append(name)
        lives.append(len(cell["data"]))
        for cyc in range(1, MAX_CYCLE + 1):
            d = cell["data"].get(cyc)
            if d is None:
                continue
            for cand in CANDIDATES:
                V, Q, rate = segment(d, cand)
                stats[cand]["points"].append(len(V))
                V, Q, noise = monotone(V, Q, increasing=(cand != "dis_stage3"))
                raw[cand][(i, cyc)] = (V, Q)
                stats[cand]["noise"].append(noise)
                if cyc == REF:
                    stats[cand]["rates"].append(rate)
        del obj, cell
        gc.collect()
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            print(f"  {i + 1}/{len(files)} cells read")

    out = {"cell_ids": np.array(ids), "n_cycles_stored": np.array(lives)}
    report = []
    for cand in CANDIDATES:
        inc = cand != "dis_stage3"
        # voltage grid: the range covered by (almost) every cycle, skipping the first 2 points in time
        # of each segment (lowest voltages for a charge, highest for a discharge)
        lo = np.array([(V[2] if inc else V[0]) if len(V) > 3 else np.nan for V, _ in raw[cand].values()])
        hi = np.array([(V[-1] if inc else V[-3]) if len(V) > 3 else np.nan for V, _ in raw[cand].values()])
        grid = np.linspace(np.nanpercentile(lo, 95), np.nanpercentile(hi, 5), POINTS)
        Qs = np.full((len(ids), MAX_CYCLE, POINTS), np.nan, dtype=np.float32)
        covered = 0
        for (i, cyc), (V, Q) in raw[cand].items():
            if len(V) < 4:
                continue
            if V[0] <= grid.min() and V[-1] >= grid.max():
                covered += 1
            Qs[i, cyc - 1] = np.interp(grid, V, Q, left=np.nan, right=np.nan)
        # fill any missing or partial cycle from the nearest earlier cycle (then later for the first ones)
        for i in range(len(ids)):
            for c in range(1, MAX_CYCLE):
                bad = np.isnan(Qs[i, c])
                Qs[i, c, bad] = Qs[i, c - 1, bad]
            for c in range(MAX_CYCLE - 2, -1, -1):
                bad = np.isnan(Qs[i, c])
                Qs[i, c, bad] = Qs[i, c + 1, bad]
        out[f"Q_{cand}"], out[f"grid_{cand}"] = Qs, grid
        pts = np.array(stats[cand]["points"])
        noise = np.array(stats[cand]["noise"])
        rates = np.round(np.array(stats[cand]["rates"]), 1)
        report.append({
            "candidate": cand,
            "voltage grid (V)": f"{grid.min():.3f} - {grid.max():.3f}",
            "points/cycle (median)": int(np.median(pts)),
            "voltage noise (mV, median)": np.nanmedian(noise),
            "cycles covering grid (%)": 100 * covered / max(1, len(raw[cand])),
            "NaN left": int(np.isnan(Qs).sum()),
            "C-rates at cycle 10": dict(pd.Series(rates).value_counts().sort_index()),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print("\nData quality of each candidate curve:")
    print(pd.DataFrame(report).round(2).to_string(index=False))

    # ---- figure: drift curves for 3 random cells (ids only, no lifetimes)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ids), size=min(3, len(ids)), replace=False)
    fig, axes = plt.subplots(len(CANDIDATES), len(pick), figsize=(5 * len(pick), 3.6 * len(CANDIDATES)),
                             squeeze=False)
    for r, cand in enumerate(CANDIDATES):
        Q, grid = out[f"Q_{cand}"], out[f"grid_{cand}"]
        for col, i in enumerate(pick):
            ax = axes[r, col]
            for k, color in zip([20, 50, 100, 200], ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]):
                ax.plot(grid, Q[i, k - 1] - Q[i, REF - 1], color=color, lw=1, label=f"cycle {k}")
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_title(f"{cand} · cell {ids[i]}", fontsize=10)
            ax.set_xlabel("Voltage (V)")
            if col == 0:
                ax.set_ylabel("Q(cycle k) - Q(cycle 10) (mAh)")
            if cand == "dis_stage3":
                ax.invert_xaxis()
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130)
    print(f"\nSaved {OUT}\nSaved {FIGURE}")


if __name__ == "__main__":
    main()