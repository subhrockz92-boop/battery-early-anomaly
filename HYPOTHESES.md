# Pre-registered predictions: external validation on HUST

Written and committed **before any score or model result was computed on HUST**. At the time of
this commit we had looked only at the data structure (`inspect_hust.py`, `hust_overview.py`) and at
drift curves of 3 randomly chosen cells shown without their lifetimes (`hust_curves.py`).

## Data
- HUST dataset (Ma et al., *Energy Environ. Sci.* 2022; Mendeley Data 10.17632/nsc7hnsg4s.2):
  77 A123 LFP/graphite cells, identical charge protocol, 77 different multi-stage discharge
  protocols, 30 °C. Cycle life = number of stored cycles (1,142 to 2,689).
- Cycles 1 to 200 of every cell; all 77 cells are used.

## Curve (chosen on data quality only, blind to lifetimes)
- **Primary:** the 1C constant-current part of the charge, 80% SOC to 3.6 V (`charge1c`):
  identical protocol for every cell, about 190 points per cycle, and drift curves that grow
  steadily with cycle number in the quality check.
- **Secondary:** the last discharge stage, 2C to 2.0 V (`dis_stage3`).
- **Exploratory only:** the 5C charge (`charge5c`), rejected as primary because its drift is
  dominated by an early break-in effect that stops growing after about 50 cycles.
- Curves: capacity on a fixed 200-point voltage grid (`hust_curves.py`); any value still missing
  at the edge of the grid is filled with the nearest valid value along voltage.

## Label and metrics
- Short-lived cell: cycle life in the bottom 25% of the 77 HUST lifetimes (HUST is treated as one
  batch). Labels are used only for evaluation.
- Metric: ROC-AUC, 95% bootstrap interval (2,000 resamples). Also Spearman correlation between
  score and short life.
- Paired comparisons: paired bootstrap of the AUC difference (2,000 resamples), two-sided p,
  Holm correction across the comparisons in H2 to H4.
- Cycles: N = 20, 30, 50, 100, 150, 200. **Primary checkpoint N = 100**; N = 200 secondary.

## Methods (all settings fixed now; nothing is tuned on HUST)
- **Our model, PCA drift detector (`pca_drift`)**: PCA with K = 5 components on the drift curves
  Q_k(V) - Q_10(V), k = 11 to 200; score = log of the norm of the drift at cycle N in the PCA space.
  To keep scoring honest, PCA is fit with 5-fold cross-fitting: for each fold, PCA is fit on the
  other 4/5 of the cells and applied to the held-out cells (random fold split, seed 0).
  No labels are used.
- **Drift formula (`dq_logvar`)**: log10 of the variance over voltage of Q_N(V) - Q_10(V). No fitting.
- **Isolation Forest**: 500 trees, seed 0, on the five drift statistics (log-variance, log-minimum
  of the absolute drift, mean, skewness, kurtosis), standardised, with the same 5-fold cross-fitting.
- **Capacity-fade slope**: negative slope of discharge capacity over cycles 2 to N.

## Predictions (at N = 100, primary curve)
- **H1 (primary):** our model detects short-lived cells: AUC > 0.5, with the 95% interval
  entirely above 0.5.
- **H2:** our model matches the drift formula: the 95% interval of AUC(ours) - AUC(dq_logvar)
  lies within ±0.10.
- **H3:** our model beats Isolation Forest: AUC difference > 0 with p_Holm < 0.05.
- **H4:** our model beats the capacity-fade slope: AUC difference > 0 with p_Holm < 0.05.
- **H5 (descriptive):** our model reaches AUC ≥ 0.8 at some N ≤ 200.

## What would count against us
- H1 fails: the self-referenced drift idea does not transfer to a new dataset and lab.
- H2 fails with our model clearly worse: PCA adds nothing robust over the formula.
- H3 or H4 fail: the advantage over standard methods was specific to the Severson data.
All outcomes will be reported, whichever way they go.

## Not testable here
- The Step 12 idea that the third PCA shape (a low-voltage discharge-tail change) detects short
  life from 20 cycles cannot be tested directly: the HUST primary curve is a charge curve, so its
  PCA shapes differ. Any analysis of PCA shapes on HUST will be labelled exploratory.

## Secondary analyses (reported, not used to judge H1 to H5)
- H1 to H4 at N = 200, and on the secondary curve `dis_stage3`.
- All methods at every N, as AUC-vs-N curves.