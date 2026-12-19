# R13: Interpolation, smoothing and monotonicity, exactly as implemented

Source: the code at commit `0da7701` (unchanged on `revision-v3`), the Severson `.mat` files, and the
Severson et al. (2019) Supplementary Information (SI). Library versions used for the reproduction: numpy 2.4.6,
scikit-learn 1.9.0, pandas 3.0.5 (Python 3.11.15).

## 1. Severson (discharge curve Q(V), 3.5 → 2.0 V)

### 1a. Upstream (done by Severson et al., not by us)
- We use the dataset field `Qdlin` (discharge capacity on a fixed voltage grid) as released. The grid
  is stored in the `.mat` files as `batch/Vdlin`. We checked it: **1000 points, linearly spaced from
  3.5 V to 2.0 V** (step 1.5015 mV).
- How `Qdlin` was built is **not documented in the public code**. The authors' repository
  (github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation) only
  reads `Qdlin` from the `.mat`. Its README calls it "linearly interpolated discharge capacity", and the
  modelling code is not public.
- SI Supplementary Fig. 29: *"Spline fits (solid lines) to the discharge capacity as a function of
  voltage … A smoothing spline accurately captures the relationship between discharge capacity and
  voltage and enables facile vector manipulation of the data."* So upstream the Q(V) curves were
  fitted with a **smoothing spline**. The SI gives no smoothing parameter, knot placement or library,
  and we could not access the main-text Methods (publisher login wall). **Exact upstream spline
  parameters: unknown. The authors should cite Severson et al. Methods / SI Fig. 29 for this step.**
- Upstream monotonicity: not stated. `Qdlin` is not strictly monotone in our data (see 1c).

### 1b. Our processing
| Used by | Grid | Operation | Code |
|---|---|---|---|
| `pca_drift` (ours), time-series models, alarms, Steps 10–20 | **200 points** | `Qdlin` (1000 pts) reshaped to (200, 5) and **averaged over each block of 5 consecutive points** (`q.reshape(200, -1).mean(axis=1)`). No other smoothing and no interpolation. | `src/make_curves.py`, lines 47–51 |
| drift formula baseline in Tables 1/3 (`dq_logvar` and the other 14 features from `features.py`) | **1000 points** | `Qdlin` used as is | `src/features.py`, `qdlin()` |

- Block averaging is a boxcar filter of width 5 × 1.5015 mV ≈ 7.5 mV followed by decimation by 5.
  The block centres run from 3.4970 V to 2.0030 V. `make_curves.py` stores the voltage axis as
  `np.linspace(3.5, 2.0, 200)` (3.5000 → 2.0000 V), so the stored voltage labels are offset from the
  block centres by at most 3 mV at the ends. This affects only plot axes, not any score.
- Broken cycles: a cycle whose `Qdlin` is missing, not 1000 long, or not finite is replaced by the
  nearest earlier valid cycle of the same cell (or the next valid one for cycle 1). This happened
  41 times (`results/logs/step09_make_curves.txt`).
- Monotonicity: **not enforced** for Severson. No isotonic regression and no spline on our side.
- Reference cycle: drift ΔQ_N = Q_N − Q_10 (`features.py` uses Q_2 instead for N = 10 only).

### 1c. Data-quality observations made during this check (for the authors; nothing was changed)
- Of the 12,400 cell-cycle curves (124 cells × cycles 1–100) on the 200-point grid, 2,345 have at least
  one point where Q decreases as V falls (4,994 of 2,467,600 point-steps). Most are tiny (< 1 mAh).
- **Six batch-1 curves are corrupt.** Rule: values outside −0.05…1.2 Ah, or a step of more than 0.1 Ah
  inside one curve. They are b1c3 cycle 12 (max 41.4 Ah), b1c4 cycle 12 (max 43.9 Ah), b1c20 cycle 13
  (−4.8 to 31.0 Ah), b1c21 cycle 13 (−7.6 to 31.0 Ah), b1c0 cycle 12 (min −0.17 Ah) and b1c36 cycle 73
  (a 0.55 Ah step inside the curve). They pass the `isfinite` / length check, so they are kept.
  (Correction 2026-12-19: the first version of this note said "six" but listed only five.)
- Three of them (b1c21 cycle 13, b1c3 cycle 12, b1c36 cycle 73) belong to training cells inside the PCA fit window. **The first two, b1c21 cycle 13 and b1c3 cycle 12,
  (cycles 11–100), dominate it.** Their drift norms are 380 and 344, against a median of 0.16 over the 3,690
  training curves, so **they account for 99.9 % of the total sum of squares the PCA sees**.
  Diagnostic only (not a change to the model): refitting the PCA without the 18 training curves with
  norm > 1 changes the explained-variance ratios from (95.9, 4.0, 0.0, 0.0, 0.0) % to
  (95.2, 2.6, 1.0, 0.6, 0.3) %. PC1 and PC2 change direction moderately (|cos| 0.89 and 0.85 with the
  originals) and PC3–PC5 change completely. **The `pca_drift` AUCs are unchanged to two decimals**
  (test / validation, N = 40: 0.94 / 0.79 both ways; N = 60: 0.96 / 0.80; N = 100: 0.96 / 0.78).
  Relevance: R11 ("PC3/PC4 explain ~0 %"), R26 (physical meaning of PC1/PC2), E6, E11.
  Scores at N ≥ 20 never use cycles 12–13 directly. They do use W, and the time-series models'
  series and `dq_logvar_smooth` include those cycles.

## 2. HUST (primary curve: 1C constant-current charge segment, 80 % SOC → 3.6 V)

Code: `src/hust_curves.py` (curves) and `src/hust_score.py::fill_edges` (edge filling).

1. **Segment extraction (`segment`, `charge1c`).** Rows with `Status == "Constant current-constant
   voltage charge"`. The constant-current part ends at the first row whose current drops below
   0.9 × the median current of the first quarter of those rows (the start of the 3.6 V CV hold); that
   row and everything after it are dropped. Q = `Capacity (mAh)` column, V = `Voltage (V)` column.
2. **Monotonicity (`monotone`).** Voltage is made monotone **in time** with isotonic regression:
   `sklearn.isotonic.IsotonicRegression(increasing=True)` (default `y_min=None, y_max=None,
   out_of_bounds="nan"`) fitted to (sample index, V). Q is not smoothed. Samples whose fitted voltage is
   identical are merged, and their Q values averaged (`np.unique` + `np.bincount`). The result is a
   strictly increasing V with one Q per V. Median voltage noise removed: 0.0 mV
   (`results/logs/step15c_hust_curves.txt`).
   The secondary curve `dis_stage3` uses the same step with `increasing=False`.
3. **Common voltage grid.** 200 points, `np.linspace(lo, hi, 200)` with
   lo = 95th percentile over all cell-cycles of each segment's 3rd voltage sample (the first two
   samples are skipped) and hi = 5th percentile of each segment's last voltage.
   charge1c: **3.3885 → 3.59725 V** (step ≈ 1.05 mV). dis_stage3: 1.9974 → 3.1122 V. charge5c: 3.1628 → 3.5146 V.
4. **Interpolation.** **Linear**, `np.interp(grid, V, Q, left=nan, right=nan)`: no extrapolation.
5. **Gaps.** Per grid point, a missing value is filled from the previous cycle of the same cell, then
   from the next cycle (for the first cycles). charge1c has no missing values left after this step.
6. **Edge filling (pre-registered).** Any value still missing at the edge of the grid is filled with
   the nearest valid value along voltage (`pandas` `ffill` then `bfill` along axis 1). This applies only to
   `dis_stage3`: 200 NaNs, i.e. one curve.
7. Cycles 1–200 per cell, 77 cells, ΔQ_N = Q_N − Q_10.

## 3. What the paper text says now vs. what the code does
- Paper Sec. IV-A: "HUST: the 1C charging stage … smoothed to be monotone". More precisely, the
  *voltage* (not Q) is made monotone in time by isotonic regression. Q(V) is then obtained by
  linear interpolation, with no smoothing.
- Paper does not state that the Severson curves are block-averaged from 1000 to 200 points, or that
  the drift-formula baseline uses the 1000-point curve while our model uses the 200-point curve.
