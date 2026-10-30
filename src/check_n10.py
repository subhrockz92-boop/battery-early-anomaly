"""Step 7: is the high test AUC of the "_dq" detectors at N = 10 real, or a batch effect?

The test set mixes batch-1 and batch-2 cells. If one batch has more short-life cells AND the
detector simply tells the batches apart, the pooled AUC looks high for the wrong reason.
Check: AUC computed WITHIN each batch separately. Real signal stays high inside each batch;
a batch effect collapses toward 0.5 inside each batch.

Run from the project root (after run_baselines.py):
    python src/check_n10.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate import RESULTS, load_labels
from run_baselines import FEATURES, MODELS

CUTOFF = 550
CHECK_MODELS = ["dq_logvar", "isolation_forest_dq", "lof_dq", "mahalanobis_dq", "logreg_SUPERVISED_dq"]


def auc_or_nan(y, s):
    return roc_auc_score(y, s) if 3 <= y.sum() <= len(y) - 3 else np.nan


def main():
    r = pd.read_csv(RESULTS)
    sec = r[(r.split == "secondary_test") & (r.cutoff == CUTOFF) & r.model.isin(CHECK_MODELS)]
    print("Batch 3 rank correlation for the degradation-only models (the rows cut off earlier):")
    print(sec.pivot(index="model", columns="N", values="rank_corr").loc[CHECK_MODELS].round(2).to_string())

    labels = load_labels().set_index("cell_id")
    test = labels[labels.split == "test"]
    print("\nTest set, short-life cells per batch:")
    for b, g in test.groupby("batch"):
        print(f"  batch {b}: {int((g.cycle_life < CUTOFF).sum())} short-life out of {len(g)}")

    feats = pd.read_csv(FEATURES)
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]
    train_ids = labels.index[labels.split == "train"]
    y_train = (labels.loc[train_ids, "cycle_life"] < CUTOFF).astype(int).to_numpy()

    for N in [10, 20, 60]:
        df = feats[feats.N == N].set_index("cell_id").loc[labels.index, cols]
        tr = df.loc[train_ids]
        rows = []
        for name in CHECK_MODELS:
            s = pd.Series(MODELS[name](tr, df, y_train), index=df.index)
            y_all = (test.cycle_life < CUTOFF).to_numpy()
            row = {"model": name, "pooled_auc": auc_or_nan(y_all, s.loc[test.index].to_numpy())}
            for b, g in test.groupby("batch"):
                y = (g.cycle_life < CUTOFF).to_numpy()
                row[f"auc_within_batch{b}"] = auc_or_nan(y, s.loc[g.index].to_numpy())
            # does the score mostly separate the batches? (AUC of score for "is batch 2")
            row["auc_score_vs_batch"] = roc_auc_score((test.batch == 2).to_numpy(), s.loc[test.index])
            rows.append(row)
        print(f"\nN = {N}, test set:")
        print(pd.DataFrame(rows).set_index("model").round(2).to_string())

    print("\nHow to read this:")
    print("  within-batch AUCs close to the pooled AUC  -> the signal is real")
    print("  within-batch AUCs near 0.5 but pooled high  -> batch effect")
    print("  auc_score_vs_batch far from 0.5 (e.g. <0.2 or >0.8) -> the score strongly tells batches apart")


if __name__ == "__main__":
    main()