"""Step 15b: what is inside a HUST cycle, and what do the 77 cells look like?

Part 1, one cell: for cycles 2, 10 and 100, a table per step of the cycle (Status): number of
rows, mean current, voltage range, capacity at the start and end of the step, and duration.
This tells us whether Capacity restarts at 0 in each step and how the multi-stage discharge looks,
so we can decide how to build each cell's curve.

Part 2, all cells: number of cycles, lifetime (rul at cycle 1), discharge capacity at cycles
2, 10 and 100, the discharge protocol (C-rate of each of the 4 discharge stages at cycle 10),
and data-quality checks (missing cycle numbers). Saved to data/processed/hust_cells.csv.

It computes NO drift scores and NO model results, so the predictions we write down next are
still made before seeing any result on HUST.

Loads one cell file at a time (about 50 MB each), so memory stays low. Takes a few minutes.

Run from the project root:
    python src/hust_overview.py
"""
import gc
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HUST = ROOT / "data" / "hust"
OUT = ROOT / "data" / "processed" / "hust_cells.csv"
NOMINAL_MAH = 1100.0
STAGES = [f"Constant current discharge_{i}" for i in range(4)]


def cell_files():
    return sorted(p for p in HUST.rglob("*.pkl")
                  if "__MACOSX" not in p.parts and not p.name.startswith("._"))


def load(path):
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    name = next(iter(obj))
    return name, obj[name]


def step_table(df):
    rows = []
    for status, g in df.groupby("Status", sort=False):
        rows.append({
            "step": status,
            "rows": len(g),
            "I mean (mA)": g["Current (mA)"].mean(),
            "C-rate": g["Current (mA)"].mean() / NOMINAL_MAH,
            "V min": g["Voltage (V)"].min(),
            "V max": g["Voltage (V)"].max(),
            "Cap start": g["Capacity (mAh)"].iloc[0],
            "Cap end": g["Capacity (mAh)"].iloc[-1],
            "t start (s)": g["Time (s)"].iloc[0],
            "t end (s)": g["Time (s)"].iloc[-1],
        })
    return pd.DataFrame(rows)


def main():
    files = cell_files()
    print(f"{len(files)} cell files")
    pd.set_option("display.width", 220)

    # ---- Part 1: inside one cell's cycles
    name, cell = load(files[0])
    print(f"\n=== Part 1: inside cell {name} ===")
    for c in [2, 10, 100]:
        if c in cell["data"]:
            print(f"\nCycle {c}:")
            print(step_table(cell["data"][c]).round(3).to_string(index=False))
    df10 = cell["data"].get(10)
    if df10 is not None:
        v = df10["Voltage (V)"].to_numpy()
        dis = df10["Status"].str.startswith("Constant current discharge").to_numpy()
        jumps = np.sum(np.diff(v[dis]) > 0.005)
        print(f"\nCycle 10 discharge: {dis.sum()} rows; voltage goes UP between rows {jumps} times "
              "(jumps where the discharge current steps down)")
    del cell
    gc.collect()

    # ---- Part 2: all cells
    print("\n=== Part 2: all cells (loading one at a time) ===")
    rows = []
    for i, f in enumerate(files, 1):
        name, cell = load(f)
        cycles = sorted(cell["data"].keys())
        row = {"cell_id": name, "n_cycles": len(cycles),
               "first_cycle": cycles[0], "last_cycle": cycles[-1],
               "missing_cycles": (cycles[-1] - cycles[0] + 1) - len(cycles),
               "cycle_life": int(cell["rul"][min(cell["rul"])]) if cell["rul"] else np.nan}
        for c in [2, 10, 100]:
            row[f"cap_c{c}"] = cell["dq"].get(c, np.nan)
        d10 = cell["data"].get(10)
        if d10 is not None:
            for k, st in enumerate(STAGES):
                g = d10[d10["Status"] == st]
                row[f"stage{k}_C"] = abs(g["Current (mA)"].mean()) / NOMINAL_MAH if len(g) else np.nan
                row[f"stage{k}_rows"] = len(g)
        rows.append(row)
        del cell
        gc.collect()
        if i % 10 == 0 or i == len(files):
            print(f"  {i}/{len(files)} cells read")

    t = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)

    print(f"\nCycle life: min {t.cycle_life.min()}, median {t.cycle_life.median():.0f}, max {t.cycle_life.max()}")
    print(f"Cycles stored per cell: min {t.n_cycles.min()}, max {t.n_cycles.max()}; "
          f"cells with missing cycle numbers: {(t.missing_cycles > 0).sum()}; "
          f"cells whose data starts after cycle 1: {(t.first_cycle > 1).sum()}")
    print(f"Discharge capacity at cycle 10 (mAh): min {t.cap_c10.min():.0f}, max {t.cap_c10.max():.0f}")
    proto = t[[f"stage{k}_C" for k in range(4)]].round(1).astype(str).agg("-".join, axis=1)
    print(f"Distinct discharge protocols (C-rates of the 4 stages at cycle 10): {proto.nunique()}")
    print("Examples:", proto.value_counts().head(5).to_dict())
    print("\nFirst 10 cells:")
    print(t.head(10).round(2).to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()