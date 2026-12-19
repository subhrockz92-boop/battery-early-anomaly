"""Step 1: build data/processed/labels.csv (one row per cell) and print the class balance.

A cell is "short_life" (the anomaly we want to catch) if it died before 550 cycles.
These labels are used ONLY for evaluation, never as model input.

Run from the project root:
    python src/make_labels.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data import load_clean, paper_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
SHORT_LIFE_CUTOFF = 550


def as_number(x):
    """cycle_life is stored as a tiny numpy array; turn it into a plain number."""
    return float(np.ravel(x)[0])


def as_text(x):
    """charge_policy may be stored as bytes, an array, or a string."""
    if isinstance(x, bytes):
        return x.decode()
    if isinstance(x, np.ndarray):
        x = np.ravel(x)[0]
        return x.decode() if isinstance(x, bytes) else str(x)
    return str(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    cells = load_clean()
    split = paper_split(cells, save_to=ROOT / "splits.json")

    # cell id -> which split it belongs to
    split_of = {cid: name for name, ids in split.items() for cid in ids}

    rows = []
    for cid, cell in cells.items():
        life = as_number(cell["cycle_life"])
        rows.append({
            "cell_id": cid,
            "batch": int(cid[1]),                      # "b1c0" -> 1
            "cycle_life": int(life),
            "short_life": int(life < SHORT_LIFE_CUTOFF),
            "split": split_of.get(cid, "unassigned"),
            "charge_policy": as_text(cell["charge_policy"]),
        })

    df = pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)
    df.to_csv(OUT / "labels.csv", index=False)

    print(f"\nSaved {len(df)} cells to {OUT / 'labels.csv'}\n")
    print("Short-life cells (cycle life < 550) in each split:")
    summary = df.groupby("split")["short_life"].agg(cells="count", short_life="sum")
    summary["percent"] = (100 * summary["short_life"] / summary["cells"]).round(1)
    print(summary.to_string())
    print(f"\nCycle life range: {df.cycle_life.min()} to {df.cycle_life.max()}")
    print(f"Distinct charging policies: {df.charge_policy.nunique()}")


if __name__ == "__main__":
    main()