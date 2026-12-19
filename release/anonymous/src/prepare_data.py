"""Convert the Severson et al. (2019) .mat batch files to pickles and load the cleaned 124-cell dataset.

Adapted from the official loader notebooks
(github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation)
with three fixes:
  - works with h5py 3.x (the old `.value` attribute was removed; we use `[()]`)
  - Linux paths (the original cleaning notebook uses Windows paths)
  - builds one batch at a time and frees memory in between (WSL has limited RAM)

Usage, from the project root:
    python src/prepare_data.py            # build every pickle that doesn't exist yet
    python src/prepare_data.py --batch 1  # build only batch 1
    python src/prepare_data.py --force    # rebuild even if pickles exist

In a notebook (opened from the notebooks/ folder):
    import sys; sys.path.append("../src")
    from prepare_data import load_clean, paper_split
    cells = load_clean()
    split = paper_split(cells, save_to="../splits.json")
"""
import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PKL = ROOT / "data" / "pickles"

MAT_FILES = {
    1: "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    2: "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    3: "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}

# our key -> field name inside the .mat file
SUMMARY_FIELDS = {"IR": "IR", "QC": "QCharge", "QD": "QDischarge", "Tavg": "Tavg",
                  "Tmin": "Tmin", "Tmax": "Tmax", "chargetime": "chargetime", "cycle": "cycle"}
CYCLE_FIELDS = {"I": "I", "Qc": "Qc", "Qd": "Qd", "Qdlin": "Qdlin", "T": "T",
                "Tdlin": "Tdlin", "V": "V", "dQdV": "discharge_dQdV", "t": "t"}

# Cleaning rules copied from the official "Load Data" notebook
B1_NO_EOL = ["b1c8", "b1c10", "b1c12", "b1c13", "b1c22"]          # never reached 80% capacity
B2_CONTINUED = ["b2c7", "b2c8", "b2c9", "b2c15", "b2c16"]          # batch-1 cells continued in batch 2
B1_TARGETS = ["b1c0", "b1c1", "b1c2", "b1c3", "b1c4"]
ADD_LEN = [662, 981, 1060, 208, 482]
B3_NOISY = ["b3c37", "b3c2", "b3c23", "b3c32", "b3c42", "b3c43"]  # noisy channels


def build_batch(b):
    """Read one .mat batch file and save it as data/pickles/batch{b}.pkl."""
    src = RAW / MAT_FILES[b]
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}\nDownload it from data.matr.io/1 into data/raw/ first.")
    PKL.mkdir(parents=True, exist_ok=True)
    out = PKL / f"batch{b}.pkl"

    bat, t0 = {}, time.time()
    with h5py.File(src, "r") as f:
        batch = f["batch"]
        n = batch["summary"].shape[0]
        for i in range(n):
            cycle_life = float(np.squeeze(f[batch["cycle_life"][i, 0]][()]))
            policy = f[batch["policy_readable"][i, 0]][()].tobytes()[::2].decode()
            s = f[batch["summary"][i, 0]]
            summary = {k: np.hstack(s[v][0, :].tolist()) for k, v in SUMMARY_FIELDS.items()}
            cyc = f[batch["cycles"][i, 0]]
            cycles = {str(j): {k: np.hstack(f[cyc[v][j, 0]][()]) for k, v in CYCLE_FIELDS.items()}
                      for j in range(cyc["I"].shape[0])}
            bat[f"b{b}c{i}"] = {"cycle_life": cycle_life, "charge_policy": policy,
                                "summary": summary, "cycles": cycles}
            print(f"  batch {b}: cell {i + 1}/{n}  ({time.time() - t0:.0f}s)", flush=True)

    with open(out, "wb") as fp:
        pickle.dump(bat, fp, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {out} ({len(bat)} cells)")
    del bat
    gc.collect()


def _load(b, cycle_fields):
    path = PKL / f"batch{b}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python src/prepare_data.py")
    with open(path, "rb") as fp:
        bat = pickle.load(fp)
    if cycle_fields is not None:  # drop within-cycle arrays we don't need, to save RAM
        for cell in bat.values():
            for c in cell["cycles"].values():
                for k in list(c):
                    if k not in cycle_fields:
                        del c[k]
        gc.collect()
    return bat


def load_clean(cycle_fields=("Qdlin",)):
    """Return the cleaned dataset as {cell_id: cell_dict}, following the official cleaning step.

    cycle_fields: which within-cycle arrays to keep. The default keeps only Qdlin (needed for
    the delta-Q(V) feature) to save memory. Pass None to keep everything.
    """
    b1 = _load(1, cycle_fields)
    for k in B1_NO_EOL:
        del b1[k]

    b2 = _load(2, cycle_fields)
    for bk, b2k, extra in zip(B1_TARGETS, B2_CONTINUED, ADD_LEN):
        cont = b2[b2k]
        b1[bk]["cycle_life"] += extra
        for j in b1[bk]["summary"]:
            add = cont["summary"][j]
            if j == "cycle":
                add = add + len(b1[bk]["summary"][j])
            b1[bk]["summary"][j] = np.hstack((b1[bk]["summary"][j], add))
        last = len(b1[bk]["cycles"])
        for j, jk in enumerate(cont["cycles"]):
            b1[bk]["cycles"][str(last + j)] = cont["cycles"][jk]
    for k in B2_CONTINUED:
        del b2[k]

    b3 = _load(3, cycle_fields)
    for k in B3_NOISY:
        del b3[k]

    cells = {**b1, **b2, **b3}
    print(f"Loaded {len(cells)} cells: batch1={len(b1)}, batch2={len(b2)}, batch3={len(b3)}")
    return cells


def paper_split(cells, save_to=None):
    """The paper's 41 train / 43 primary-test / 40 secondary-test split, as lists of cell IDs."""
    keys = list(cells)
    n1 = sum(k.startswith("b1") for k in keys)
    n2 = sum(k.startswith("b2") for k in keys)
    n3 = sum(k.startswith("b3") for k in keys)
    assert (n1, n2, n3) == (41, 43, 40), f"Unexpected cell counts {n1, n2, n3}; check cleaning"
    split = {
        "train": [keys[i] for i in range(1, n1 + n2 - 1, 2)],
        "test": [keys[i] for i in list(range(0, n1 + n2, 2)) + [83]],
        "secondary_test": keys[n1 + n2:],
    }
    if save_to:
        Path(save_to).write_text(json.dumps(split, indent=2))
        print(f"Saved split to {save_to}")
    return split


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, choices=[1, 2, 3], help="build only this batch")
    ap.add_argument("--force", action="store_true", help="rebuild even if the pickle exists")
    args = ap.parse_args()
    for b in [args.batch] if args.batch else [1, 2, 3]:
        if (PKL / f"batch{b}.pkl").exists() and not args.force:
            print(f"batch{b}.pkl already exists, skipping (use --force to rebuild)")
            continue
        print(f"Building batch {b} from {MAT_FILES[b]} ...")
        build_batch(b)