# R09: Provenance of the main hyper-parameters (reference cycle 10, K = 5, 200-point grid)

Factual record from `git log` / `git show` on branch `main` (HEAD `0da7701`). No interpretation.
All times are commit times (UTC), as recorded by git.

## Limits of this record
- Git records only what was **committed**. Runs, notebooks or code edits that were never committed
  are not visible. The commit time is when a file was committed, not when it was written or first run.
- `notebooks/` is empty in every commit. No `.ipynb` file appears anywhere in the history.
- The values below never changed in any commit. `git log -G "K = |REF = |POINTS = " -- src` shows
  only additions, never a modification to a different value.

## Timeline

| Commit | Time (UTC) | What was committed | Test / batch-3 results that existed in the repo by then |
|---|---|---|---|
| `e5d410d` | 2026-10-28 10:41 | Step 1: labels and split (`make_labels.py`) | none |
| `137ff22` | 2026-10-28 10:45 | Step 2: evaluator (`evaluate.py`, splits train / test / secondary_test, cutoffs 400/550/700) | none (no model scores yet) |
| **`c5e5d67`** | **2026-10-28 10:53** | **Step 3: `features.py`. First appearance of the reference cycle: `ref = 2 if N <= 10 else 10`.** The same script prints a preview: `dq_logvar` rank correlation on train / test / secondary_test and the pooled test AUC (cutoff 550). | No committed result files. The preview in the same commit computes test and secondary-test numbers when run. |
| `894be14` | 2026-10-30 17:10 | Step 4: baselines. `results/results.csv` committed (72 rows each for train / test / secondary_test; pooled AUC, cutoffs 550/700) | test + batch-3 AUC (pooled label) for 6 baselines incl. `dq_logvar` (ref = 10) |
| `38bf497` | 2026-10-30 17:13 | Step 5: `feature_check.py` (feature correlations on train and batch 3) | as above, plus batch-3 feature correlations when run |
| `60a0ad7` | 2026-10-30 17:21 | Step 6: `_dq` detectors | as above, more models |
| `95c2fc3` | 2026-10-30 17:38 | Step 8: batch-safe evaluation (`auc_rel`, `rank_corr_within`) | batch-safe test + batch-3 AUC for 10 baselines (committed in `results.csv`) |
| **`4159fae`** | **2026-10-30 17:46** | **Step 9: `make_curves.py`. First appearance of `POINTS = 200`** (Qdlin 1000 → 200 points by averaging blocks of 5) **and module constant `REF = 10`.** Also writes `results/curves_overview.png`: batch-3 cells only, per-cycle log-variance coloured by cycle life. | everything from Step 8 |
| `95c956d` | 2026-10-30 18:03 | Step 10: trajectory scores on the 200-point curves (`REF = 10`) | batch-safe test + batch-3 AUC of `dq_logvar_point` etc. on the 200-point grid (committed; e.g. batch-3 `dq_logvar_point` AUC 0.80 at N = 40, 0.81 at N = 60) |
| **`ae223b9`** | **2026-11-04 09:58** | **Step 11: `latent_drift.py`. First appearance of `K = 5`** (and of PCA). The same script prints test and batch-3 AUC and within-batch ρ for `pca_drift`, `pca_drift_white`, `pca_resid`, and an analysis table of each PC's correlation with short life on train and batch 3. | everything above |
| `2df2916` … `50e5681` | 2026-11-04 10:16–10:54 | Steps 12–14 reuse `REF, K = 10, 5` | — |
| `71d49c2` | 2026-11-04 11:47 | HUST pre-registration (`HYPOTHESES.md`) fixes K = 5, ref 10, 200-point grid for HUST | no HUST scores |

## Answers to the three factual questions

1. **Reference cycle 10.** First committed in `c5e5d67` (2026-10-28 10:53), the first script that computes any
   model score. No test or batch-3 result was committed before it. The script in that commit
   computes test and secondary-test numbers for the `ref = 10` feature when it is run. The value is the
   one in Severson et al. (2019), whose features use ΔQ₁₀₀₋₁₀(V) (Supplementary Note 1 of that paper).
2. **200-point grid.** First committed in `4159fae` (2026-10-30 17:46). Before that commit, batch-safe test and
   batch-3 AUCs of the 1000-point `dq_logvar` baseline were already committed (`95c2fc3`, 17:38).
   No committed version of the code uses a grid size other than 200 (curves) or 1000 (`features.py`).
3. **K = 5.** First committed in `ae223b9` (2026-11-04 09:58). Before that commit, batch-safe test and
   batch-3 AUCs of all baselines and of the 200-point variance scores were committed. The same commit
   prints the test and batch-3 AUC of `pca_drift` with K = 5. No committed version uses another K.
   The Step 11 log reports cumulative explained variance 95.9 % (1 PC) and 100.0 % (2–5 PCs).
