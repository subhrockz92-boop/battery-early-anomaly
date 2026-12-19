# Final report of the revision (interim v2 → v3)

All four phases are complete and committed locally on branch `revision-v3` (nothing pushed, uploaded or made
public). Clean-checkout test passed: a fresh clone + raw data → `bash revision/run_all.sh` → every result CSV,
table, macro and figure byte-identical to the committed versions; `check_numbers.py` PASS; paper text identical.

## 1. Results that change the paper's story
- **Severson et al.'s published supervised models match or beat ours (R3, E4).** Test set: tie (0.84–0.98).
  Validation set: the discharge model is higher, 0.90 / 0.91 / 0.86 vs ours 0.79 / 0.80 / 0.78 at N = 40 / 60 / 100
  (not significant; only 10 short-lived cells). "Ties a supervised model" must be reworded.
- **Our score is the drift norm (R6, E5).** Ranks cells like ‖ΔQ_N‖ (Spearman 0.998–1.000 everywhere), identical
  AUCs including HUST. Supports reframing the contribution as "whole drift vs variance + batch-safe evaluation".
- **Honest bolding (R14, E2):** ours is the best in 1 of 8 columns of Table 1; after Holm (80 tests) almost no
  method is significantly below the column best.
- **The reference cycle drives the HUST result (R12, E6):** reference 5 / 10 / 20 → HUST AUC 0.61 / 0.87 / 0.91;
  K, grid and fit window barely matter (≤ 0.02).
- **Two v2 explanations fail:** "long-lived cells are the outliers" is not significant anywhere (v2's own
  comparison p = 0.43; E9); "PC2 = plateau shift" is driven by two corrupt training curves that hold 99.9 % of the
  PCA's sum of squares (ρ with the dQ/dV peak shift 0.71 → 0.26 when they are removed; E11).
- **The drift formula's sign flips on HUST (R22, E10):** inverted, it scores 0.69–0.72 at every N — better than
  ours before 100 cycles.
- **Data problems:** six corrupt discharge curves and two corrupt capacity values (R13 note, E12). Cleaning them
  changes no main AUC but lifts some baselines slightly (supplement, Table XIII).

Supporting v2: the batch confound is clean (R17, E1); detectors given our exact input still fail (R15, E3); after
tuning on training cells, 12 of 14 time-series models are significantly below ours on test (R16, E8); method
ranking stable across label definitions (R10, E7); all 278 v2 numbers reproduce from raw data.

## 2. New key numbers for the abstract
- Confound: supervised model 0.87 (original metric) vs 0.60 (batch-safe) at 10 cycles; batch-only score 0.93 vs 0.50.
- Ours from 40 cycles: test 0.94–0.96 (95 % CI about ±0.17), validation set 0.78–0.80. Best tuned time-series
  model on test 0.78.
- HUST, pre-registered: 0.87 [0.78, 0.94] at 100 cycles; 4 of 5 predictions held, H2 failed.
- Alarms: HUST (150 cycles, 5 % target) 14 of 20 caught, 2 false alarms in 57; validation set 0–2 of 10 caught at
  any setting (threshold does not transfer); first alarm at about 6–8 % of a cell's lifetime.

## 3. Skipped, and why
- Prose / literature (R4, R5, R7, R8, R26 citations, R27, R28, R30, R31): instructions said not to rewrite prose;
  the 31 affected sentences are red in the PDF and listed in `CLAIMS_TO_REVIEW.md`.
- `.mat` → pickle conversion not re-run (pickles existed); everything after it ran from raw data.
- `pdflatex` not tested (built with Tectonic 0.17.0); palette validator not run (no Node.js); Severson's
  upstream smoothing-spline parameters are not published; `requirements.txt` left as is (pinned versions in
  `requirements-lock.txt`).

## 4. Manual steps for the authors
1. R21: public, timestamped pre-registration link (GitHub tag + Zenodo DOI, or OSF; anonymised for review).
   Commit `71d49c2` is dated 4 Nov 2026 11:47 UTC, twelve minutes before the first HUST score (`56d31f1`, 11:59).
2. R29: upload `release/anonymous/` to anonymous.4open.science; re-run `bash revision/make_anonymous_release.sh`
   first (it checks for names, e-mails, paths and git metadata).
3. Proofread `paper/main.tex` against the v2 PDF (it was retyped, incl. equations and Fig. 1).
4. Rewrite the red sentences using `CLAIMS_TO_REVIEW.md`, then turn the marks off (`\revisionmarksfalse`).
5. Decide whether the main model should use the cleaned curves (AUC unchanged; matters for the PC1/PC2 description).

## Where things are
`paper/` (main.pdf, main.tex, generated tables / figures / numbers.tex), `results/revision/` (all CSVs,
CLAIMS_TO_REVIEW.md, CHANGES.md, R09_provenance.md, R13_method_details.md), `REVISION_LOG.md` (decisions,
deviations, seeds, run times). `bash revision/run_all.sh` rebuilds everything from raw data (~45 min);
`bash paper/build.sh` rebuilds just the paper.
