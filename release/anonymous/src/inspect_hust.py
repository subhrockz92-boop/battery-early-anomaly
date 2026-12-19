"""Step 15: look at how the HUST dataset is stored, before writing any code that uses it.

Prints which files are in data/hust/, then the nested structure of ONE cell's file
(keys, table columns, a few rows, how many cycles), so we can decide how to extract
the discharge and charge curves. It computes no scores.

Note: .pkl files are Python pickles. Loading a pickle can run code stored inside it, so only
load pickles from a source you trust (here: the dataset authors' Mendeley record).

Run from the project root, after downloading and unzipping the data into data/hust/:
    python src/inspect_hust.py
"""
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HUST = ROOT / "data" / "hust"


def describe(obj, depth=0, max_depth=4, name="root"):
    pad = "  " * depth
    if isinstance(obj, dict):
        keys = list(obj.keys())
        print(f"{pad}{name}: dict with {len(keys)} keys, first: {keys[:8]}")
        if depth < max_depth and keys:
            # show the first key, and also any key that looks important
            show = [keys[0]] + [k for k in keys[1:] if str(k).lower() in ("data", "rul", "dq", "summary", "cycle_life")]
            for k in show[:4]:
                describe(obj[k], depth + 1, max_depth, name=f"[{k!r}]")
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} of length {len(obj)}")
        if obj and depth < max_depth:
            describe(obj[0], depth + 1, max_depth, name="[0]")
    elif isinstance(obj, pd.DataFrame):
        print(f"{pad}{name}: DataFrame {obj.shape}, columns: {list(obj.columns)}")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print("\n".join(pad + "    " + line for line in obj.head(4).to_string().splitlines()))
        for col in obj.columns:
            if obj[col].dtype == object or obj[col].nunique() <= 12:
                vals = Counter(obj[col].astype(str)).most_common(8)
                print(f"{pad}    values of {col!r}: {vals}")
    elif isinstance(obj, pd.Series):
        print(f"{pad}{name}: Series of length {len(obj)}, first values {obj.head(4).tolist()}")
    elif isinstance(obj, np.ndarray):
        print(f"{pad}{name}: array {obj.shape} {obj.dtype}, first values {obj.ravel()[:4]}")
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {str(obj)[:80]}")


def main():
    if not HUST.exists():
        sys.exit(f"Missing {HUST}. Download the dataset and unzip it there first.")
    # skip the hidden "__MACOSX/._name" copies that zips made on a Mac often contain
    files = [p for p in HUST.rglob("*") if p.is_file()
             and "__MACOSX" not in p.parts and not p.name.startswith("._")]
    print(f"{len(files)} files under {HUST}")
    for ext, n in Counter(p.suffix.lower() for p in files).most_common():
        print(f"  {ext or '(no extension)'}: {n}")
    zips = [p for p in files if p.suffix.lower() == ".zip"]
    if zips and len(files) == len(zips):
        sys.exit("Only zip files found: unzip them first (cd data/hust && unzip <file>.zip)")
    print("First few files:", [str(p.relative_to(HUST)) for p in sorted(files)[:6]])

    pkls = sorted(p for p in files if p.suffix.lower() == ".pkl")
    csvs = sorted(p for p in files if p.suffix.lower() in (".csv", ".xlsx", ".xls"))
    mats = sorted(p for p in files if p.suffix.lower() in (".mat", ".h5", ".hdf5"))

    if pkls:
        f = pkls[0]
        print(f"\n=== Structure of {f.name} ({f.stat().st_size / 1e6:.1f} MB) ===")
        with open(f, "rb") as fh:
            obj = pickle.load(fh)
        describe(obj)
    elif csvs:
        f = csvs[0]
        print(f"\n=== {f.name} ===")
        df = pd.read_csv(f) if f.suffix.lower() == ".csv" else pd.read_excel(f)
        describe(df)
    elif mats:
        f = mats[0]
        print(f"\n=== {f.name} ===")
        try:
            import h5py
            with h5py.File(f, "r") as h:
                h.visit(lambda k: print("  ", k, getattr(h[k], "shape", "")))
        except OSError:
            from scipy.io import loadmat
            describe({k: v for k, v in loadmat(f).items() if not k.startswith("__")})
    else:
        print("\nNo .pkl, .csv/.xlsx or .mat files found; tell Claude what file types are there.")


if __name__ == "__main__":
    main()