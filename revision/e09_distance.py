"""E9 (R18): 'long-lived cells sit farther from the centre of the data'.

Space: the 15 early-cycle features of the v2 anomaly detectors (features.csv at cycle N), each standardised with
the TRAINING cells' mean and standard deviation (sklearn StandardScaler fit on the 41 training cells at that N).
Distance: Euclidean distance of a cell's standardised feature vector to the training mean (the origin), in
units of training standard deviations.
Test: two-sided Mann-Whitney U, short-lived (batch-safe label, q = 0.25) vs other cells, N in {40, 60, 100}, on the
test and validation sets (Holm over these 6 tests). Effect size: rank-biserial r = 2 U / (n+ n-) - 1, with U the
statistic of the short-lived group (r < 0: short-lived cells are CLOSER to the centre).
Also reported, not in the Holm family: per batch inside the test set (the pooled test set mixes two batches),
and the v2 computation (training cells, old label life < 550), which gave '3.64 vs 3.20' at N = 40.
Per-cell distances are stored too (metric 'distance', key = cell id) for the figure.

Run:  python revision/e09_distance.py      Output: results/revision/E9_distance.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats  # noqa: E402
from registry import Registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NS = [40, 60, 100]
SPACE = "15 early-cycle features, standardised with training mean/SD; Euclidean distance to the training mean"


def mwu(short, other):
    u = mannwhitneyu(short, other, alternative="two-sided")
    return u.statistic, u.pvalue, 2 * u.statistic / (len(short) * len(other)) - 1


def main():
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]
    L = stats.labels().set_index("cell_id")
    reg = Registry("E9_distance")
    tests = []
    for N in NS:
        F = feats[feats.N == N].set_index("cell_id").loc[L.index, cols]
        tr = L.split == "train"
        sc = StandardScaler().fit(F[tr])
        dist = pd.Series(np.linalg.norm(sc.transform(F), axis=1), index=L.index)
        for sp in ["train", "test", "validation"]:
            d = L[L.split == sp]
            for cell, v in dist.loc[d.index].items():
                reg.add("distance", "distance", v, input=SPACE, split=sp, N=N, key=cell,
                        notes=f"short_rel={int(d.loc[cell, 'short_rel'])}; batch {int(d.loc[cell, 'batch'])}")
        sets = [("test", None, "short_rel", True), ("validation", None, "short_rel", True),
                ("test", 1, "short_rel", False), ("test", 2, "short_rel", False), ("train", None, "life550", False)]
        for sp, b, lab, main_family in sets:
            d = L[(L.split == sp) & ((L.batch == b) if b else True)]
            y = (d.cycle_life < 550).astype(int) if lab == "life550" else d.short_rel
            s, o = dist.loc[d.index[y == 1]], dist.loc[d.index[y == 0]]
            U, p, r = mwu(s, o)
            key = f"batch {b}" if b else ("label life<550 (v2)" if lab == "life550" else "")
            note = f"n+ = {len(s)}, n- = {len(o)}; {'Holm family' if main_family else 'not in the Holm family'}"
            for metric, v in [("mean_distance_short", s.mean()), ("mean_distance_other", o.mean()),
                              ("median_distance_short", s.median()), ("median_distance_other", o.median()),
                              ("mwu_U", U), ("rank_biserial", r)]:
                reg.add("distance", metric, v, input=SPACE, split=sp, N=N, key=key, notes=note)
            if main_family:
                tests.append((sp, N, key, p, note))
            else:
                reg.add("distance", "mwu_p", p, input=SPACE, split=sp, N=N, key=key, p_raw=p, notes=note)
    for (sp, N, key, p, note), q in zip(tests, stats.holm([t[3] for t in tests])):
        reg.add("distance", "mwu_p", p, input=SPACE, split=sp, N=N, key=key, p_raw=p, p_holm=q,
                family="E9 Mann-Whitney (2 splits x 3 N)", notes=note)
    reg.save()
    df = reg.frame()
    t = df[df.metric.isin(["mean_distance_short", "mean_distance_other", "rank_biserial", "mwu_p"])]
    print(t.pivot_table(index=["split", "key", "N"], columns="metric", values="value").round(3).to_string())
    print(df[df.metric == "mwu_p"][["split", "key", "N", "p_raw", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
