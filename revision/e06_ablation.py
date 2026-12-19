"""E6 (R12): one-at-a-time ablation of the PCA drift model. The main configuration is NOT changed.

Main: reference cycle 10, K = 5, 200-point grid, PCA fit on the training cells' drift curves at cycles 11..100.
Variants (one setting changed at a time):
  K              1, 2, 3, 10
  reference      5, 20   (fit window becomes ref+1..100; N = 20 would be undefined for ref 20)
  grid           100 points (block mean of 10 Qdlin points), 400 points (linear interpolation of the 1000-point
                 Qdlin; 1000/400 is not an integer block). HUST: the 1C charge segment re-gridded with the same
                 code as src/hust_curves.py, at 100 / 400 points.
  fit window     cycles 11..N (only the cycles the model may see at N) instead of 11..100
  data cleaning  the six corrupt batch-1 curves (R13) replaced by the nearest earlier valid cycle, as for the
                 other broken cycles (authors' decision D4b). Severson only.
Reported: batch-safe AUC [95% CI] on test and validation at N in {40, 60, 100}; HUST (exploratory, not
pre-registered) AUC [95% CI] at N = 100 with the same 5-fold cross-fitting (folds seed 0); explained-variance
ratio of every component (K = 10) on the main data and on the cleaned data.

Run:  python revision/e06_ablation.py      Output: results/revision/E6_ablation.csv
"""
import gc
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import stats  # noqa: E402
from registry import Registry  # noqa: E402

import hust_curves as HC  # noqa: E402
import hust_score as H  # noqa: E402

NS = [40, 60, 100]
EXPLOR = "exploratory (not pre-registered)"
MAIN = dict(K=5, ref=10, grid=200, window="11-100", clean=False)
VARIANTS = ([("main", MAIN)]
            + [(f"K={k}", {**MAIN, "K": k}) for k in [1, 2, 3, 10]]
            + [(f"ref={r}", {**MAIN, "ref": r}) for r in [5, 20]]
            + [(f"grid={g}", {**MAIN, "grid": g}) for g in [100, 400]]
            + [("window=11-N", {**MAIN, "window": "11-N"})]
            + [("clean corrupt curves", {**MAIN, "clean": True})])


# ------------------------------------------------------------------ curves
def sev_curves():
    Q200, cid, _ = common.sev_q200()
    raw = common.sev_raw()
    assert (raw["cell_ids"] == cid).all()
    Q1000 = raw["Q"]
    v1000 = raw["voltage"]
    v400 = np.linspace(3.5, 2.0, 400)
    Q400 = np.stack([[np.interp(v400[::-1], v1000[::-1], q[::-1])[::-1] for q in cell] for cell in Q1000])
    clean = Q200.copy()
    pos = {c: i for i, c in enumerate(cid)}
    for c, k in common.corrupt_cycles():
        clean[pos[c], k - 1] = clean[pos[c], k - 2]
    return {200: Q200, 100: Q1000.reshape(*Q1000.shape[:2], 100, 10).mean(axis=3), 400: Q400}, clean, cid


def hust_charge1c(points_list=(100, 200, 400)):
    """Re-grid the HUST 1C charge segment at several grid sizes with the code of src/hust_curves.py."""
    path = common.CACHE / "hust_charge1c_grids.npz"
    if not path.exists():
        files = HC.cell_files()
        raw = {}
        ids = []
        for i, f in enumerate(files):
            with open(f, "rb") as fh:
                obj = pickle.load(fh)
            name = next(iter(obj))
            ids.append(name)
            for cyc in range(1, HC.MAX_CYCLE + 1):
                d = obj[name]["data"].get(cyc)
                if d is None:
                    continue
                V, Q, _ = HC.segment(d, "charge1c")
                V, Q, _ = HC.monotone(V, Q, increasing=True)
                raw[(i, cyc)] = (V, Q)
            del obj
            gc.collect()
        lo = np.array([V[2] if len(V) > 3 else np.nan for V, _ in raw.values()])
        hi = np.array([V[-1] if len(V) > 3 else np.nan for V, _ in raw.values()])
        out = {"cell_ids": np.array(ids)}
        for P in points_list:
            grid = np.linspace(np.nanpercentile(lo, 95), np.nanpercentile(hi, 5), P)
            Qs = np.full((len(ids), HC.MAX_CYCLE, P), np.nan, dtype=np.float32)
            for (i, cyc), (V, Q) in raw.items():
                if len(V) >= 4:
                    Qs[i, cyc - 1] = np.interp(grid, V, Q, left=np.nan, right=np.nan)
            for i in range(len(ids)):
                for c in range(1, HC.MAX_CYCLE):
                    bad = np.isnan(Qs[i, c])
                    Qs[i, c, bad] = Qs[i, c - 1, bad]
                for c in range(HC.MAX_CYCLE - 2, -1, -1):
                    bad = np.isnan(Qs[i, c])
                    Qs[i, c, bad] = Qs[i, c + 1, bad]
            out[f"Q{P}"] = Qs
        np.savez_compressed(path, **out)
    d = np.load(path, allow_pickle=True)
    return {P: H.fill_edges(d[f"Q{P}"].astype(float)) for P in points_list}, d["cell_ids"]


# ------------------------------------------------------------------ scoring
def fit_W(dQ_rows, K, seed=0):
    return PCA(n_components=K, random_state=seed).fit(dQ_rows)


def sev_scores(Q, cfg, train, Ns):
    ref, K = cfg["ref"], cfg["K"]
    dQ = Q - Q[:, ref - 1:ref, :]
    out = {}
    for N in Ns:
        last = 100 if cfg["window"] == "11-100" else N
        W = fit_W(dQ[train, ref:last, :].reshape(-1, dQ.shape[2]), K).components_
        out[N] = np.log10(np.linalg.norm(dQ[:, N - 1, :] @ W.T, axis=1) + 1e-12)
    return out


def hust_scores(Q, cfg, folds, N=100):
    ref, K = cfg["ref"], cfg["K"]
    dQ = Q - Q[:, ref - 1:ref, :]
    last = 200 if cfg["window"] == "11-100" else N      # HUST main fit window: cycles 11..200 (pre-registered)
    s = np.full(len(Q), np.nan)
    for tr, te in folds:
        W = fit_W(dQ[tr, ref:last, :].reshape(-1, dQ.shape[2]), K, seed=H.SEED).components_
        s[te] = np.log10(np.linalg.norm(dQ[te, N - 1, :] @ W.T, axis=1) + 1e-12)
    return s


def main():
    reg = Registry("E6_ablation")
    sev, sev_clean, cid = sev_curves()
    L = stats.labels().set_index("cell_id").loc[cid]
    train = (L.split == "train").to_numpy()
    # explained variance, K = 10, main and cleaned data
    for label, Q in [("main data", sev[200]), ("clean corrupt curves", sev_clean)]:
        dQ = Q - Q[:, 9:10, :]
        p = fit_W(dQ[train, 10:100, :].reshape(-1, dQ.shape[2]), 10)
        for k, r in enumerate(p.explained_variance_ratio_):
            reg.add("pca_drift", "explained_variance_ratio", r, input="dQ curve, 200 pts", split="train",
                    key=f"PC{k + 1}", notes=label, family=label)
    h_grids, h_ids = hust_charge1c()
    hd = common.hust_data()
    assert (h_ids == hd["ids"]).all()
    assert np.allclose(h_grids[200], hd["Q"]["charge1c"], equal_nan=True), "HUST re-gridding does not reproduce the main curve"
    print("HUST re-gridding reproduces the main 200-point curve exactly.", flush=True)
    for label, Qh in [("main data", h_grids[200])]:
        dQ = Qh - Qh[:, 9:10, :]
        ev = np.mean([fit_W(dQ[tr, 10:200, :].reshape(-1, dQ.shape[2]), 10, H.SEED).explained_variance_ratio_
                      for tr, _ in hd["folds"]], axis=0)
        for k, r in enumerate(ev):
            reg.add("pca_drift", "explained_variance_ratio", r, input="charge1c", dataset="hust", split="hust",
                    key=f"PC{k + 1}", notes=f"{EXPLOR}; mean over the 5 cross-fitting folds", family=label)
    y_h = hd["y"]
    for name, cfg in VARIANTS:
        Q = sev_clean if cfg["clean"] else sev[cfg["grid"]]
        sc = sev_scores(Q, cfg, train, NS)
        desc = f"K={cfg['K']}, ref={cfg['ref']}, grid={cfg['grid']}, window={cfg['window']}, clean={cfg['clean']}"
        for split in ["test", "validation"]:
            k = (L.split == split).to_numpy()
            for N in NS:
                res = stats.joint_bootstrap({"v": sc[N][k]}, L.short_rel.to_numpy()[k], L.batch.to_numpy()[k]).iloc[0]
                reg.add("pca_drift", "auc_batchsafe", res.value, input=desc, split=split, N=N, ci_low=res.ci_low,
                        ci_high=res.ci_high, key=name, notes="main configuration" if name == "main" else "ablation")
        if not cfg["clean"]:
            s = hust_scores(h_grids[cfg["grid"]], cfg, hd["folds"])
            if name == "main":
                assert np.allclose(s, H.all_scores(hd["Q"]["charge1c"], hd["cap"])[100]["pca_drift"])
            res = stats.joint_bootstrap({"v": s}, y_h, np.ones(len(y_h))).iloc[0]
            reg.add("pca_drift", "auc", res.value, input=desc + " (1C charge segment)", dataset="hust", split="hust",
                    N=100, ci_low=res.ci_low, ci_high=res.ci_high, key=name, notes=f"{EXPLOR}; 5-fold cross-fitting")
        print(f"  {name}: done", flush=True)
    reg.save()
    df = reg.frame()
    a = df[df.metric.isin(["auc_batchsafe", "auc"])]
    print(a.pivot_table(index="key", columns=["split", "N"], values="value").loc[[v for v, _ in VARIANTS]].round(2).to_string())
    ev = df[df.metric == "explained_variance_ratio"].pivot_table(index="key", columns=["dataset", "family"], values="value")
    print((100 * ev).round(2).loc[[f"PC{k}" for k in range(1, 11)]].to_string())


if __name__ == "__main__":
    main()
