"""Step 9: save every cell's discharge curve Q(V) for cycles 1..100, and plot how the curves drift.

Saves data/processed/qv_curves.npz with
  Q         array (124 cells, 100 cycles, 200 voltage points): discharge capacity vs voltage,
            Qdlin downsampled from 1000 to 200 points by averaging blocks of 5
  cell_ids  cell order (same as labels.csv)
  voltage   the 200 voltage values (3.5 V down to 2.0 V, as in Severson et al.)

Saves results/curves_overview.png (batch 3 only, so batch differences can't mislead):
  left/middle  delta-Q curves (Q_k - Q_10) at cycles 20..100 for the shortest- and longest-lived cell
  right        log variance of delta-Q at EVERY cycle, one line per cell, coloured by lifetime:
               shows when short- and long-life cells separate, and how noisy one cycle is

Run from the project root:
    python src/make_curves.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import load_labels
from features import qdlin
from prepare_data import load_clean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "qv_curves.npz"
FIGURE = ROOT / "results" / "curves_overview.png"
MAX_CYCLE = 100
POINTS = 200
REF = 10


def main():
    labels = load_labels()
    ids = labels["cell_id"].to_numpy()
    cells = load_clean()

    Q = np.full((len(ids), MAX_CYCLE, POINTS), np.nan, dtype=np.float32)
    broken = []   # (cell, cycle) pairs whose curve is missing or malformed
    for i, cid in enumerate(ids):
        for c in range(1, MAX_CYCLE + 1):
            q = qdlin(cells[cid], c)
            if q.size != 1000 or not np.isfinite(q).all():
                broken.append((cid, c))
                continue
            Q[i, c - 1] = q.reshape(POINTS, -1).mean(axis=1)
    del cells

    # Fill each broken cycle with the nearest earlier good cycle (or the next good one for cycle 1).
    for i in range(len(ids)):
        for c in range(1, MAX_CYCLE):
            if np.isnan(Q[i, c, 0]):
                Q[i, c] = Q[i, c - 1]
        for c in range(MAX_CYCLE - 2, -1, -1):
            if np.isnan(Q[i, c, 0]):
                Q[i, c] = Q[i, c + 1]

    if broken:
        by_cycle = {}
        for cid, c in broken:
            by_cycle.setdefault(c, []).append(cid)
        print(f"Broken curves filled from a neighbouring cycle: {len(broken)}")
        for c, cs in sorted(by_cycle.items()):
            print(f"  cycle {c}: {len(cs)} cells" + (f" ({', '.join(cs)})" if len(cs) <= 6 else ""))
    print(f"Saved shape {Q.shape}; non-finite values left: {int((~np.isfinite(Q)).sum())}")
    voltage = np.linspace(3.5, 2.0, POINTS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, Q=Q, cell_ids=ids, voltage=voltage)
    print(f"Saved {OUT}")

    # ---- figure: batch 3 only
    b3 = np.flatnonzero(labels["batch"].to_numpy() == 3)
    life = labels["cycle_life"].to_numpy()
    shortest, longest = b3[np.argmin(life[b3])], b3[np.argmax(life[b3])]
    dQ = Q - Q[:, REF - 1:REF, :]                          # Q_k - Q_10 for every cycle k

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    cmap = plt.cm.viridis
    for ax, idx in zip(axes[:2], [shortest, longest]):
        for k in [20, 40, 60, 80, 100]:
            ax.plot(voltage, dQ[idx, k - 1], color=cmap(k / 110), label=f"cycle {k}")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set(title=f"{ids[idx]} (lives {life[idx]} cycles): Q(cycle k) - Q(cycle 10)",
               xlabel="Voltage (V)", ylabel="delta Q (Ah)")
        ax.invert_xaxis()
        ax.legend(fontsize=7)
    lo, hi = axes[0].get_ylim()
    lo2, hi2 = axes[1].get_ylim()
    for ax in axes[:2]:
        ax.set_ylim(min(lo, lo2), max(hi, hi2))           # same scale, so the two cells compare fairly

    ks = np.arange(REF + 1, MAX_CYCLE + 1)
    logvar = np.log10(dQ[:, REF:, :].var(axis=2) + 1e-12)  # one value per cell per cycle
    norm = matplotlib.colors.LogNorm(life[b3].min(), life[b3].max())
    for idx in b3:
        axes[2].plot(ks, logvar[idx], color=plt.cm.plasma_r(norm(life[idx])), lw=0.9, alpha=0.8)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=plt.cm.plasma_r)
    fig.colorbar(sm, ax=axes[2], label="cycle life")
    axes[2].set(title="Batch 3: log variance of delta Q at every cycle",
                xlabel="Cycle k", ylabel="log10 var(Q_k - Q_10)")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"Saved {FIGURE}")


if __name__ == "__main__":
    main()