"""E11 (R26): do the first two drift shapes track simple physical quantities?

Training cells only, cycles k = 11..100 (3,690 cell-cycles), the six corrupt curves (R13) excluded.
  z_1, z_2        amounts of PC1 and PC2 in the drift dQ_k = Q_k - Q_10 (z = W dQ_k). W = the main model's PCA,
                  and, as a check, the PCA refit after replacing the six corrupt curves (D4b). The sign of a PC
                  is arbitrary, so only |rho| and its consistency matter.
  capacity loss   Q_10(2.0 V) - Q_k(2.0 V)  (Ah; discharge capacity read at the end of the 200-point curve)
  peak shift      V_peak(k) - V_peak(10) (mV), V_peak = voltage of the largest dQ/dV value between 3.0 and 3.3 V
                  on the 1000-point Qdlin curve, after a 15-point (~22 mV) moving average of Q, refined by a
                  parabola through the peak and its two neighbours
Reported: Spearman rho pooled over all cell-cycles, and the median over cells of the within-cell rho over cycles
(removes between-cell differences). No citations or degradation-mode claims are made here; the authors add
the LLI / LAM interpretation with references.

Run:  python revision/e11_components_physical.py
Outputs: results/revision/E11_components_physical.csv, results/revision/E11_points.csv (for the figure)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import OUTDIR, Registry  # noqa: E402

REF, K = 10, 5


def peak_voltage(Q1000, V1000, lo=3.0, hi=3.3, w=15):
    """Voltage of the largest dQ/dV between lo and hi (V) for every curve in Q1000 (..., 1000)."""
    kern = np.ones(w) / w
    Qs = np.apply_along_axis(lambda q: np.convolve(q, kern, mode="same"), -1, Q1000)
    g = -np.gradient(Qs, V1000, axis=-1)                # V falls along the grid, Q rises: dQ/dV > 0
    m = (V1000 >= lo) & (V1000 <= hi)
    idx = np.flatnonzero(m)
    sub = g[..., m]
    j = np.argmax(sub, axis=-1)
    j = np.clip(j, 1, sub.shape[-1] - 2)
    y0, y1, y2 = (np.take_along_axis(sub, (j + d)[..., None], -1)[..., 0] for d in (-1, 0, 1))
    denom = y0 - 2 * y1 + y2
    off = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / denom, 0.0)
    step = V1000[1] - V1000[0]
    return V1000[idx[j]] + off * step


def main():
    Q, cid, _ = common.sev_q200()
    raw = common.sev_raw()
    L = stats.labels().set_index("cell_id").loc[cid]
    train = (L.split == "train").to_numpy()
    tr_ids = cid[train]
    bad = {(c, k) for c, k in common.corrupt_cycles()}
    clean = Q.copy()
    pos = {c: i for i, c in enumerate(cid)}
    for c, k in bad:
        clean[pos[c], k - 1] = clean[pos[c], k - 2]
    Ws = {}
    for label, QQ in [("main W", Q), ("W after cleaning (D4b)", clean)]:
        dQ = QQ - QQ[:, REF - 1:REF, :]
        Ws[label] = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, dQ.shape[2])).components_
    dQ = Q - Q[:, REF - 1:REF, :]
    cap_loss = Q[:, REF - 1, -1][:, None] - Q[:, :, -1]                 # Ah, cells x cycles
    vpk = peak_voltage(raw["Q"][train], raw["voltage"])                 # train cells x 100 cycles
    shift = 1000 * (vpk - vpk[:, REF - 1:REF])                          # mV
    rows = []
    for i_tr, c in enumerate(tr_ids):
        i = pos[c]
        for k in range(REF + 1, 101):
            if (c, k) in bad:
                continue
            rows.append(dict(cell_id=c, cycle=k, cap_loss=cap_loss[i, k - 1], peak_shift_mV=shift[i_tr, k - 1],
                             **{f"{lab}|z{j + 1}": float(dQ[i, k - 1] @ W[j]) for lab, W in Ws.items() for j in range(2)}))
    P = pd.DataFrame(rows)
    P.to_csv(OUTDIR / "E11_points.csv", index=False)
    reg = Registry("E11_components_physical")
    n_excl = 41 * 90 - len(P)
    for lab in Ws:
        for z in ["z1", "z2"]:
            for q, unit in [("cap_loss", "Ah"), ("peak_shift_mV", "mV")]:
                r = spearmanr(P[f"{lab}|{z}"], P[q]).correlation
                within = P.groupby("cell_id").apply(lambda g: spearmanr(g[f"{lab}|{z}"], g[q]).correlation,
                                                    include_groups=False)
                note = (f"{lab}; training cells, cycles 11-100, {len(P)} cell-cycles ({n_excl} corrupt excluded); "
                        f"{q} in {unit}; PC sign is arbitrary")
                reg.add(f"pca_{z}", "spearman_pooled", r, input=q, split="train", key=lab, notes=note)
                reg.add(f"pca_{z}", "spearman_within_cell_median", float(within.median()), input=q, split="train",
                        key=lab, notes=note + "; median over 41 cells of the per-cell rho over cycles")
                reg.add(f"pca_{z}", "spearman_within_cell_q1", float(within.quantile(0.25)), input=q, split="train", key=lab)
                reg.add(f"pca_{z}", "spearman_within_cell_q3", float(within.quantile(0.75)), input=q, split="train", key=lab)
    reg.add("peak", "median_peak_voltage_cycle10", float(np.median(vpk[:, REF - 1])), input="V", split="train",
            notes="median dQ/dV peak voltage at cycle 10 (training cells)")
    reg.add("peak", "median_peak_shift_cycle100_mV", float(np.median(shift[:, 99])), input="mV", split="train")
    reg.add("capacity", "median_cap_loss_cycle100_Ah", float(np.median(cap_loss[train, 99])), input="Ah", split="train")
    reg.save()
    df = reg.frame()
    print(df[df.metric.str.startswith("spearman")].pivot_table(index=["key", "method", "input"], columns="metric",
                                                                 values="value").round(2).to_string())
    print(df[~df.metric.str.startswith("spearman")][["method", "metric", "value"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
