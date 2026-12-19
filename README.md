# Early detection of short-lived battery cells from their first cycles

The goal is to flag lithium-ion cells that will die early, using only their first N cycles
(N = 10 to 200) and **no lifetime labels**. Each cell is compared with its own cycle 10: the drift of
its capacity-voltage curve, dQ_N(V) = Q_N(V) - Q_10(V), is projected onto a few drift shapes learned
with PCA, and the size of that projection is the anomaly score (`pca_drift`).

- **Development data:** Severson et al. (2019), 124 LFP cells in 3 batches. Batches 1 and 2 are split
  into train and test (`splits.json`), and batch 3 is a secondary test.
- **External validation:** HUST (Ma et al. 2022), 77 cells from another lab. The predictions were
  written in `HYPOTHESES.md` and committed **before** any HUST result was computed.
- **Labels** (bottom 25% of lifetimes within a batch) are used only for evaluation, except in the
  models marked `_SUPERVISED`, which are there as reference ceilings.

## Setup

Python 3.11.

```
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, for the LSTM in ts_models.py
```

The datasets are not included because they are about 20 GB. Download them into:

| Dataset | Source | Put it in |
|---|---|---|
| Severson (3 `.mat` batch files) | https://data.matr.io/1 | `data/raw/` |
| HUST (77 `.pkl` cell files) | Mendeley Data, doi 10.17632/nsc7hnsg4s.2 | `data/hust/` (any subfolder) |

Every script is run from the project root (`python src/<script>.py`). Intermediate files go to
`data/processed/`, and tables and figures go to `results/`.

## Run order

Each script's docstring gives its full method, inputs and outputs.

**Severson: data and baselines**

| Step | Script | What it does |
|---|---|---|
| 0 | `prepare_data.py` | Converts the `.mat` files to pickles and applies the official cleaning |
| 1 | `make_labels.py` | Writes cycle-life labels and the train/test split |
| 2, 8 | `evaluate.py` | Shared evaluator for every model; batch-safe AUC (pairs only within a batch) |
| 3 | `features.py` | Severson features plus the delta-Q(V) curves |
| 4, 6 | `run_baselines.py` | Capacity slope, dq_logvar formula, Isolation Forest, LOF, Mahalanobis, supervised logistic regression |
| 5 | `feature_check.py` | Analysis only: which features track lifetime |
| 7 | `check_n10.py` | Checks whether a high early AUC is really a batch effect |

**Severson: our model**

| Step | Script | What it does |
|---|---|---|
| 9 | `make_curves.py` | Per-cycle Q(V) curves for cycles 1 to 100 |
| 10 | `trajectory.py` | Scores built from every cycle 11..N, not just cycle N |
| 11 | `latent_drift.py` | **PCA drift model (`pca_drift`)**: learned drift shapes, no labels |
| 12 | `shape_labels.py` | Signed shapes, and how many labels a supervised model needs |
| 13, 14 | `compare.py` | Paired bootstrap tests (Holm-corrected) of `pca_drift` against every baseline |

**HUST external validation**

| Step | Script | What it does |
|---|---|---|
| 15 | `inspect_hust.py`, `hust_overview.py` | Data structure only, no scores |
| 15c | `hust_curves.py` | Builds the candidate curves; the curve is chosen on data quality, blind to lifetimes |
| 16 | `HYPOTHESES.md` | Pre-registered predictions H1 to H5 (commit `71d49c2`) |
| 17 | `hust_score.py` | Tests H1 to H5 exactly as pre-registered |
| 18 | `why_drift.py` | *Exploratory*, done after seeing the results: why the formula fails on HUST |

**Extensions**

| Step | Script | What it does |
|---|---|---|
| 19 | `alarms.py` | Conformal alarms: yes/no decisions with a controlled false-alarm rate |
| 20 | `ts_models.py` | `pca_drift` against standard time-series models (ARIMA, Holt, Kalman, CUSUM, DTW-kNN, LSTM-AE, ROCKET) |
| — | `demo.py` | Live demo: scores unseen cells, raises alarms, then shows their true lifetimes |

Quick demo after steps 0, 1 and 9:

```
python src/demo.py                    # shortest- and longest-lived test cell at N = 40
python src/demo.py --N 60 --alpha 0.05
```

## Notes on rigour

- Every fitted model is fit on training cells only (or with 5-fold cross-fitting on HUST), and test
  cells contribute only cycles up to N.
- In the Severson test set, short life is confounded with batch, so the main metrics are computed
  within each batch (see `evaluate.py`).
- HUST settings were fixed in advance and nothing was tuned on HUST. Analyses done after seeing
  the results are labelled exploratory.
