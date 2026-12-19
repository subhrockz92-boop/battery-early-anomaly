"""Step 5: which features actually track battery lifetime, and does that hold on batch 3?

For every feature and every N, prints the Spearman rank correlation between the feature and
SHORTNESS of life (-cycle_life):
   +1 = higher feature value -> dies earlier, -1 = higher value -> lives longer, 0 = no relation.

This is ANALYSIS, not a model: it uses the labels to understand the data, so its numbers
must not be used to pick features for the unsupervised models and then report test results.

Also checks the "long-life cells are the outliers" idea: how spread out are short- vs long-life
cells in feature space?

Run from the project root:
    python src/feature_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from evaluate import load_labels

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.csv"
pd.set_option("display.width", 200)


def corr_table(feats, labels, split, cols):
    ids = labels.index[labels["split"] == split]
    life = labels.loc[ids, "cycle_life"].to_numpy()
    out = {}
    for N in sorted(feats["N"].unique()):
        df = feats[feats["N"] == N].set_index("cell_id").loc[ids]
        out[N] = {c: spearmanr(df[c], -life).correlation for c in cols}
    t = pd.DataFrame(out)
    return t.loc[t[100].abs().sort_values(ascending=False).index].round(2)


def main():
    feats = pd.read_csv(FEATURES)
    labels = load_labels().set_index("cell_id")
    cols = [c for c in feats.columns if c not in ("cell_id", "N")]

    print("TRAIN cells: correlation of each feature with short life (columns = N)")
    print(corr_table(feats, labels, "train", cols).to_string())
    print("\nBATCH 3 (secondary_test): same, to see which relationships survive a new batch")
    print(corr_table(feats, labels, "secondary_test", cols).to_string())

    # Who is the outlier? Average distance from the centre of the training cells, by class.
    print("\nSpread in feature space (train cells, standardised features):")
    ids = labels.index[labels["split"] == "train"]
    short = (labels.loc[ids, "cycle_life"] < 550).to_numpy()
    for N in sorted(feats["N"].unique()):
        X = StandardScaler().fit_transform(feats[feats["N"] == N].set_index("cell_id").loc[ids, cols])
        dist = np.linalg.norm(X - X.mean(axis=0), axis=1)
        print(f"  N = {N:3d}: mean distance from centre  short-life = {dist[short].mean():.2f}"
              f"   long-life = {dist[~short].mean():.2f}")
    print("If long-life cells are further from the centre, they are the 'outliers', which explains why"
          "\nIsolation Forest / LOF / Mahalanobis scored below 0.5.")


if __name__ == "__main__":
    main()