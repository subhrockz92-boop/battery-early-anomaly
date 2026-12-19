# Changes per reviewer comment (interim v2 → v3)

Table / figure numbers refer to `paper/main.pdf` (v3). "Flagged" = the sentence is red in the PDF and listed in
`CLAIMS_TO_REVIEW.md` for the authors to rewrite; the revision did not rewrite claims or prose.
All numbers come from `results/revision/*.csv` through `paper/numbers.tex` and `paper/tables/*.tex`
(`revision/check_numbers.py` passes).

| R | What was done | Files / tables / figures changed | Key numbers old → new |
|---|---|---|---|
| R1 | Evidence collected (E10); title not changed (authors' wording). Flagged. | Table IX, Fig. 8; CLAIMS #1, #24 | validation alarms: 1 of 10 (v2) → 0–2 of 10 at every α, N (E10) |
| R2 | "Unseen batch" → "validation set (batch 3)" everywhere; abstract claim vs Mahalanobis flagged. | main.tex; CLAIMS #2, #3, #14, #20 | Mahalanobis, test, N = 60: p_Holm 0.066 → 0.052 (20,000 paired resamples) |
| R3 | Severson et al.'s variance / discharge / full elastic-net models implemented (features checked against their SI), trained on the 41 training cells (4-fold CV), added to Table III; fairness check with corrupt capacity values cleaned (E12). Flagged. | `E4_severson_elasticnet.csv`, `E12_qd_glitch_fairness.csv`; Table III (last rows), Table XIII; CLAIMS #5, #15, #16, #30 | validation: Severson discharge 0.90 / 0.91 / 0.86 vs ours 0.79 / 0.80 / 0.78 (N = 40 / 60 / 100); logistic regression gap at test N = 40 now significant (p_Holm 0.046) |
| R4 | Not rewritten (prose). Flagged. | CLAIMS #6 | — |
| R5 | Not addressed (citations and motivation numbers are the authors' task). | — | — |
| R6 | E5: score vs plain drift norm, shift, shape and single PCs on test, validation and HUST. Flagged. | `E5_norm_components.csv`; Table V; CLAIMS #7, #11, #28 | Spearman(ours, ‖ΔQ_N‖) 1.00 → 0.998–1.000 everywhere; identical AUCs to the plain norm |
| R7 | Not addressed (literature, authors). | — | — |
| R8 | Not addressed (citation check, authors). | — | — |
| R9 | Hyper-parameter provenance from git history; ablation of the settings. Flagged. | `R09_provenance.md`; Table VI; CLAIMS #8 | reference cycle 10 set 28 Oct (before any result); grid 200 (30 Oct) and K = 5 (4 Nov) after batch-safe test / batch-3 AUCs existed; HUST AUC 0.61 / 0.87 / 0.91 for reference cycle 5 / 10 / 20 |
| R10 | Label quantiles 0.10 / 0.25 / 0.33: counts per batch and split, AUCs and per-batch AUCs. Counts for q = 0.25 and one sentence added to Sec. III-C (blue). | `E7_label_sensitivity.csv`; Tables X, XI (supplement) | n+/n− at q = 0.25: test batch 1 7/14, batch 2 5/17, validation 10/30, HUST 20/57; ours (test, N ≥ 40) 0.94–0.99 for every q |
| R11 | Fig. 2 regenerated with all five PCs, labelled axis ("loading, unit-norm shape"), 8 pt fonts; explained variance for K = 10 on main, cleaned and HUST data; corrupt curves documented. | Fig. 2, Table VI caption, `R13_method_details.md` §1c | PC1–PC5 95.9 / 4.0 / 0.0 / 0.0 / 0.0 % → cleaned 95.9 / 2.3 / 1.0 / 0.6 / 0.1 % |
| R12 | One-at-a-time ablation: K, reference cycle, grid, PCA window, corrupt curves replaced. | `E6_ablation.csv`; Table VI | K, grid, window, cleaning: ≤ 0.02 change; reference cycle 5 → HUST 0.61, 20 → 0.91 |
| R13 | Exact interpolation / smoothing / monotonicity steps documented; one factual sentence in Sec. IV-A (blue). | `R13_method_details.md`; main.tex IV-A | Severson: block mean of 5 of the 1000-point Qdlin (upstream smoothing spline, parameters not published); HUST: isotonic regression of V in time + linear interpolation |
| R14 | Table I of v2 → Table III with 95 % CIs, honest bolding, daggers (Holm over 80 tests). | `E2_table1_ci.csv`; Table III | ours bold in 1 of 8 columns (test N = 40); drift formula bold at test N = 100 (0.98 vs 0.96); Holt-capacity bold at validation N = 20 (0.59 vs 0.50) |
| R15 | Isolation Forest / LOF / Mahalanobis on the raw 200-point ΔQ_N and on z_N, plus HUST (exploratory). | `E3_detectors_dq.csv`; Table IV | best: Mahalanobis on ΔQ_N, test 0.68–0.77, validation 0.38–0.46, HUST ≤ 0.45 |
| R16 | Every time-series model tuned on the training cells (≤ 20 configurations, 5-fold CV); Table 2 rebuilt from the tuned models, v2 settings moved to the supplement. Flagged. | `E8_timeseries_tuned.csv`, `E8_chosen_configs.json`; Table VII, Table XII; CLAIMS #4, #18, #19 | best rival on test 0.81 (Holt, v2) → 0.78 (Kalman, tuned); significantly below ours: 9 of 14 (v2) → 12 of 14 (tuned) |
| R17 | Batch-confound table and figure: original AUC, batch-membership AUC, batch-safe AUC, validation ρ for every method. | `E1_confound.csv`; Table I, Fig. 4; CLAIMS #9, #12 | supervised model at N = 10: 0.87 original vs 0.60 batch-safe; pure batch indicator 0.93 vs 0.50 |
| R18 | Space and distance defined, Mann–Whitney U with rank-biserial effect size, strip/box figure. Flagged. | `E9_distance.csv`; Fig. 9 (supplement); CLAIMS #13, #17, #26 | v2 comparison p = 0.43; test / validation p_Holm = 1.0 |
| R19 | Flagged together with R3. | CLAIMS #5, #15, #30 | see R3 |
| R20 | Batch 3 renamed "validation" in code output, CSV split names, table headers, figure titles and paper text. | all `results/revision/*.csv`, `paper/tables`, `paper/figures`, main.tex | — |
| R21 | Manual step for the authors (public timestamped pre-registration link). Flagged. | `REVISION_LOG.md` (manual steps); CLAIMS #21, #31 | — |
| R22 | Negated drift formula on HUST (exploratory) with shape-only and shift-only parts. Flagged. | `E10_alarms.csv`; CLAIMS #6, #22 | negated formula 0.69–0.72 at every N; ours 0.42–0.48 up to N = 50 |
| R23 | Detection time as a share of lifetime (α = 10 %). Flagged. | `E10_detection_time.csv`; CLAIMS #23 | HUST median 8.1 % of life (IQR 7.4–8.6 %), Severson test 6.2 % (3.3–9.0 %); "2.3×" → 2.5 (median / median; v2 value not traceable) |
| R24 | Every figure regenerated from the CSVs: paper names only, axis labels in words with units, ≥ 8 pt at column width (checked automatically), colour-blind palette plus line styles / markers / hatching. | `revision/make_figures.py`; Figs. 2–9 | — |
| R25 | Calibration size and p-value resolution for every alarm setting; alarm table for test, validation and HUST. Flagged in abstract / conclusion context. | `E10_alarms.csv`; Table IX, Fig. 8 caption; CLAIMS #24 | n = 30 (step 0.032) Severson; 43–49 (≤ 0.020) HUST |
| R26 | PC amounts vs capacity loss and dQ/dV peak shift on training cells (no citations added). Flagged. | `E11_components_physical.csv`; Fig. 3; CLAIMS #10 | z₁ ↔ capacity loss ρ −0.94 (pooled); z₂ ↔ peak shift 0.71 (main PCA) / 0.26 (cleaned PCA) |
| R27 | Not rewritten; items to add listed. | CLAIMS #27 | intervals ±0.15 → ±0.17 |
| R28 | Not rewritten. Flagged. | CLAIMS #28 | — |
| R29 | Anonymised code package prepared in Phase 4 (not uploaded). Manual step for the authors. | `release/anonymous/` (Phase 4); CLAIMS #31 | — |
| R30 | Not addressed (authorship, template; authors). | — | — |
| R31 | Not addressed; `references.bib` reproduces the 19 v2 references unchanged for the authors to verify and extend. | `paper/references.bib` | — |

Additional changes not tied to one comment: paired tests now use 20,000 within-batch resamples (D10); data-quality
findings (six corrupt discharge curves, two corrupt capacity values; `R13_method_details.md`, E12); the v2 paper was
reproduced exactly (278 of 278 numbers, `baseline_reproduction.csv`).
