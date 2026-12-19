Console output of every analysis script, one file per script (regenerated 2026-11-27).
Each file starts with the command that produced it; most end with run time and peak memory.
Run from the project root in pipeline order; re-running reproduced every CSV in results/ exactly.

our_model.txt              summary: all results for our model (pca_drift), extracted from the logs below
step01_make_labels.txt     Step 1   labels, train/test/batch-3 split, class balance
step03_features.txt        Step 3   feature extraction + dq_logvar preview
step04_baselines.txt       Step 4/6 baseline models (batch-safe AUC and rank correlation)
step05_feature_check.txt   Step 5   which features track lifetime (analysis only)
step07_check_n10.txt       Step 7   N = 10 batch-effect check
step09_make_curves.txt     Step 9   per-cycle discharge curves
step10_trajectory.txt      Step 10  trajectory scores using every cycle
step11_latent_drift.txt    Step 11  PCA drift model (our model)
step12_shape_labels.txt    Step 12  signed shapes and label efficiency
step13_14_compare.txt      Step 13/14 paired bootstrap significance tests
step15b_hust_overview.txt  Step 15b HUST dataset overview
step15c_hust_curves.txt    Step 15c HUST curve data quality
step17_hust_score.txt      Step 17  HUST external validation, pre-registered H1-H5
step18_why_drift.txt       Step 18  why the formula fails on HUST (exploratory)
step19_alarms.txt          Step 19  conformal alarms
ts_models.txt              Step 20  our model vs standard time-series models
