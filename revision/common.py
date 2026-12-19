"""Shared, cached inputs for the Phase-2 experiments (cache in data/processed/revision/, git-ignored).

  sev_v2_scores()   every v2 Severson score {N: {method: pd.Series by cell_id}}, N in {10, 20, 40, 60, 100}
                    (computed by revision/r00_paper_v2.py::severson_scores with the existing src/ code)
  sev_raw()         per cell, cycles 1..100: Qdlin on the 1000-point grid (3.5 -> 2.0 V), per-cycle temperature
                    integral (int T dt, degC * min), and the summary series QD, IR, chargetime, Tavg, Tmax;
                    broken Qdlin cycles filled exactly as src/make_curves.py does
  sev_q200()        the main 200-point curves (data/processed/qv_curves.npz)
  hust_data()       HUST curves, lifetimes, labels and capacity (as src/hust_score.py)
  corrupt_cycles()  the six corrupt batch-1 curves found in Phase 0 (R13 section 1c)
"""
import gc
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stats  # noqa: E402,F401  (puts src/ on the path)

ROOT = HERE.parent
CACHE = ROOT / "data" / "processed" / "revision"
CORRUPT = [("b1c0", 12), ("b1c3", 12), ("b1c4", 12), ("b1c20", 13), ("b1c21", 13), ("b1c36", 73)]


def corrupt_cycles():
    """(cell_id, cycle) of the six corrupt batch-1 curves (R13, section 1c): values outside -0.05..1.2 Ah
    or a step > 0.1 Ah inside the curve."""
    return list(CORRUPT)


def sev_v2_scores():
    path = CACHE / "sev_v2_scores.pkl"
    if not path.exists():
        import r00_paper_v2
        S, *_ = r00_paper_v2.severson_scores()
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(S, f)
    with open(path, "rb") as f:
        return pickle.load(f)


def sev_q200():
    d = np.load(ROOT / "data" / "processed" / "qv_curves.npz", allow_pickle=True)
    return d["Q"].astype(float), d["cell_ids"], d["voltage"]


def _fill_broken(Q, ok):
    """src/make_curves.py rule: a broken cycle takes the nearest earlier valid cycle (next one for cycle 1)."""
    for i in range(Q.shape[0]):
        for c in range(1, Q.shape[1]):
            if not ok[i, c] and ok[i, c - 1]:
                Q[i, c], ok[i, c] = Q[i, c - 1], True
        for c in range(Q.shape[1] - 2, -1, -1):
            if not ok[i, c] and ok[i, c + 1]:
                Q[i, c], ok[i, c] = Q[i, c + 1], True
    return Q


def sev_raw(max_cycle=100):
    path = CACHE / "sev_raw.npz"
    if not path.exists():
        from prepare_data import B1_NO_EOL, B2_CONTINUED, B3_NOISY, _load
        ids = pd.read_csv(ROOT / "data" / "processed" / "labels.csv")["cell_id"].to_numpy()
        pos = {c: i for i, c in enumerate(ids)}
        n = len(ids)
        Q = np.full((n, max_cycle, 1000), np.nan, np.float32)
        ok = np.zeros((n, max_cycle), bool)
        tint = np.full((n, max_cycle), np.nan)
        summ = {k: np.full((n, max_cycle), np.nan) for k in ["QD", "IR", "chargetime", "Tavg", "Tmax"]}
        drop = set(B1_NO_EOL) | set(B2_CONTINUED) | set(B3_NOISY)
        for b in [1, 2, 3]:
            bat = _load(b, ("Qdlin", "T", "t"))
            for cid, cell in bat.items():
                if cid in drop or cid not in pos:
                    continue
                i = pos[cid]
                for c in range(1, max_cycle + 1):
                    cyc = cell["cycles"].get(str(c - 1))
                    if cyc is None:
                        continue
                    q = np.asarray(cyc["Qdlin"], float).ravel()
                    if q.size == 1000 and np.isfinite(q).all():
                        Q[i, c - 1], ok[i, c - 1] = q, True
                    T, t = np.asarray(cyc["T"], float).ravel(), np.asarray(cyc["t"], float).ravel()
                    good = np.isfinite(T) & np.isfinite(t)
                    if good.sum() > 2:
                        tint[i, c - 1] = np.trapezoid(T[good], t[good])
                for k in summ:
                    v = np.asarray(cell["summary"][k], float).ravel()[:max_cycle]
                    summ[k][i, :len(v)] = v
            del bat
            gc.collect()
            print(f"  sev_raw: batch {b} read", flush=True)
        Q = _fill_broken(Q.astype(float), ok)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, Q=Q.astype(np.float32), cell_ids=ids, tint=tint, **summ)
    d = np.load(path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["Q"] = out["Q"].astype(float)
    out["voltage"] = np.linspace(3.5, 2.0, 1000)
    return out


def hust_data():
    import hust_score as H
    data = np.load(H.CURVES, allow_pickle=True)
    ids = data["cell_ids"]
    life = data["n_cycles_stored"].astype(float)
    y = (life <= np.quantile(life, 0.25)).astype(int)
    curves = {c: H.fill_edges(data[f"Q_{c}"].astype(float)) for c in H.CURVE_ORDER}
    grids = {c: data[f"grid_{c}"] for c in H.CURVE_ORDER}
    return dict(ids=ids, life=life, y=y, Q=curves, grid=grids, cap=H.load_capacity(ids),
                folds=list(__import__("sklearn.model_selection", fromlist=["KFold"]).KFold(
                    H.FOLDS, shuffle=True, random_state=H.SEED).split(np.arange(len(ids)))))
