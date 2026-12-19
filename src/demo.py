"""Live demo: score unseen Severson cells with the trained PCA drift model and raise alarms.

For each chosen cell the demo
  1. trains the PCA encoder on the 41 training cells' drift curves (no labels),
  2. computes the cell's drift  dQ_N(V) = Q_N(V) - Q_10(V)  and its score  s_N = log10 ||W dQ_N||,
  3. compares the score with known-normal training cells (conformal p-value) and says alarm yes/no,
  4. only then reveals the cell's true lifetime, and plots its curves and drift.

Same settings as latent_drift.py and alarms.py (K = 5, reference cycle 10, calibration on the normal
training cells), so the numbers match the paper.

Run from the project root (after make_curves.py):
    python src/demo.py                         # shortest- and longest-lived test cell, N = 40
    python src/demo.py --N 60 --alpha 0.05
    python src/demo.py --cell b1c0 b2c3        # any cell ids from labels.csv
Output: printed report + results/demo.png
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from evaluate import load_labels

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "data" / "processed" / "qv_curves.npz"
FIGURE = ROOT / "results" / "demo.png"
REF, K = 10, 5


def p_value(cal, s):
    """Conformal p-value: (1 + #normal calibration cells scoring >= s) / (n + 1)."""
    return (1 + np.sum(cal >= s)) / (len(cal) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", nargs="*", help="cell ids (default: shortest- and longest-lived test cell)")
    ap.add_argument("--N", type=int, default=40, help="cycles used (11..100)")
    ap.add_argument("--alpha", type=float, default=0.10, help="target false-alarm rate")
    args = ap.parse_args()

    data = np.load(CURVES, allow_pickle=True)
    ids = list(data["cell_ids"])
    V, Q = data["voltage"], data["Q"].astype(float)
    lab = load_labels().set_index("cell_id").loc[ids]
    split = lab["split"].to_numpy()
    short = lab["short_rel"].to_numpy().astype(bool)
    train = split == "train"

    # 1. train the PCA encoder on training cells only, no labels
    dQ = Q - Q[:, REF - 1:REF, :]
    pca = PCA(n_components=K, random_state=0).fit(dQ[train, REF:, :].reshape(-1, Q.shape[2]))
    W = pca.components_
    print(f"PCA trained on {train.sum()} training cells ({train.sum() * (Q.shape[1] - REF)} drift curves); "
          f"shape 1 explains {pca.explained_variance_ratio_[0]:.1%}, shape 2 {pca.explained_variance_ratio_[1]:.1%}")

    # 2. score every cell at cycle N
    score = np.log10(np.linalg.norm(dQ[:, args.N - 1, :] @ W.T, axis=1) + 1e-12)
    cal = score[train & ~short]                       # normal training cells = calibration set
    print(f"Calibration: {len(cal)} normal training cells; alarm if p <= {args.alpha:.2f}\n")

    if not args.cell:
        t = lab[lab["split"] == "test"]
        args.cell = [t["cycle_life"].idxmin(), t["cycle_life"].idxmax()]

    fig, axes = plt.subplots(len(args.cell), 2, figsize=(10, 3.2 * len(args.cell)), squeeze=False)
    for row, cid in zip(axes, args.cell):
        if cid not in ids:
            raise SystemExit(f"Unknown cell id {cid}; see data/processed/labels.csv")
        i = ids.index(cid)
        same_batch = (lab["batch"].to_numpy() == lab["batch"].iloc[i]) & (split != "train")
        rank = int((score[same_batch] > score[i]).sum()) + 1
        p = p_value(cal, score[i])
        alarm = p <= args.alpha

        # 3. the decision, before looking at the answer
        print(f"=== Cell {cid}  (batch {lab['batch'].iloc[i]}, {split[i]} split, model never trained on it: {not train[i]})")
        print(f"  score s_{args.N} = {score[i]:.2f}   (rank {rank} of {same_batch.sum()} unseen cells in its batch; 1 = most drift)")
        print(f"  conformal p-value = {p:.3f}   ->  ALARM: {'YES' if alarm else 'no'}")

        # 4. reveal the truth
        life = int(lab["cycle_life"].iloc[i])
        truth = "short-lived (bottom 25% of its batch)" if short[i] else "normal"
        verdict = "correct" if alarm == short[i] else ("missed" if short[i] else "false alarm")
        print(f"  true cycle life = {life} cycles -> {truth};  the alarm was {verdict}\n")

        row[0].plot(V, Q[i, REF - 1], label="cycle 10")
        row[0].plot(V, Q[i, args.N - 1], ls="--", label=f"cycle {args.N}")
        row[0].invert_xaxis()
        row[0].set(title=f"{cid}: discharge curves (life {life} cycles)", xlabel="Voltage (V)",
                   ylabel="Discharge capacity (Ah)")
        row[0].legend()
        row[1].plot(V, dQ[i, args.N - 1], color="C3")
        row[1].axhline(0, color="grey", lw=0.8)
        row[1].invert_xaxis()
        row[1].set(title=f"drift, score {score[i]:.2f}, p = {p:.3f}, alarm {'YES' if alarm else 'no'}",
                   xlabel="Voltage (V)", ylabel="Q_N - Q_10 (Ah)")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"Saved {FIGURE}")


if __name__ == "__main__":
    main()