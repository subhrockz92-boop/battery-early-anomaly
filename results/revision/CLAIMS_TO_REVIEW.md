# Sentences to review (interim v3)

Each sentence below is shown **in red** in `paper/main.pdf`, tagged with its reviewer comment. Nothing here was
rewritten by the revision scripts: the numbers inside these sentences are already the new ones (generated macros),
but the wording is v2's. "Old" = v2 PDF, "New" = now in v3. Sources are in `results/revision/`.

Numbers that are now different only because of better statistics are explained in `REVISION_LOG.md` (D7, D8, D10):
CIs use 2,000 within-batch resamples, paired tests 20,000, seed 2027.

## Title and abstract

| # | Where | Sentence (v2 wording) | R | Old → new | Why it needs attention |
|---|---|---|---|---|---|
| 1 | Title | "Self-Referenced Discharge-Curve Drift for **Batch-Invariant, Label-Free** Early Detection …" | R1, R9 | — | The ranking transfers, the threshold does not: validation set 0–2 of 10 short-lived cells caught at every α ∈ {5, 10, 20 %} and N ∈ {40, 60, 100} (E10, Table IX). Labels choose the calibration cells and define the quartile threshold (R9). Batch-membership AUC of our own score is 0.84–0.85 at N ≥ 60 (E1). |
| 2 | Abstract | "about 0.80 on **an unseen batch**" | R2, R20 | wording only | Batch 3 was inspected during development (Sec. V-E). v3 already says "the validation set (batch 3)"; check the sentence still reads as intended. |
| 3 | Abstract | "It is significantly better than Isolation Forest, LOF, **Mahalanobis distance** and capacity fade" | R2 | Mahalanobis, test, N = 60: p_Holm 0.066 → **0.052** (still not significant) | Contradicts Sec. V-C. Also: on the **validation set** only capacity fade is significantly worse (p_Holm 0.040 / 0.038 at N = 40 / 60); Isolation Forest, LOF and Mahalanobis are not (p_Holm 0.21–0.49) (R00, family T1). With the detectors' Holm family of E3, Mahalanobis at test N = 60 is p_Holm 0.038 — significance depends on the family, so state the family. |
| 4 | Abstract | "beats seven standard time-series models on the test set (**best: 0.81**) while tying the best of them on the unseen batch" | R16 | best rival on test, N = 40/60: 0.81 (Holt-capacity, v2 settings) → **0.78** (Kalman-capacity, tuned; Table VII) | After tuning, 12 of 14 model–input pairs are significantly below ours on test at N = 40 or 60; the two that are not are ROCKET on capacity (p_Holm 0.059) and ROCKET on drift (0.126) (E8). On the validation set tuned DTW-capacity is 0.82 vs ours 0.79 / 0.80 (n.s.). |
| 5 | Abstract | "and **ties a supervised model** trained on all labels" | R3, R19 | — | Against Severson et al.'s published elastic-net models (E4, last rows of Table III): test set tie (differences −0.03…+0.10, all p_Holm = 1); **validation set: the discharge model is higher**: 0.90 / 0.91 / 0.86 vs ours 0.79 / 0.80 / 0.78 at N = 40 / 60 / 100 (not significant, p_Holm ≥ 0.86). With the two corrupt capacity values cleaned (E12) the discharge model also exceeds ours on test: 0.95 / 0.98 / 0.97. Against the logistic regression, the gap at test N = 40 is now significant (p_Holm 0.291 at N = 60, **0.046** at N = 40; v2 said "not significant"). |
| 6 | Abstract | "and four of five predictions held" | R4, R22 | — | R4: abstract has too many numbers; state the failed prediction plainly. R22: the failure is H2 (tie with the drift formula); the formula's sign flips on HUST (negated: 0.69–0.72 at every N, E10). |

## Introduction and method

| # | Where | Sentence | R | Old → new | Why |
|---|---|---|---|---|---|
| 7 | Contributions, bullet 2 | "A label-free PCA drift model that … scores the whole drift rather than its variance" | R6 | Spearman(ours, ‖ΔQ_N‖₂) 1.00 → **0.998–1.000** in every split and N (E5) | The plain L2 norm of ΔQ_N gives **identical AUCs** on test, validation and HUST (Table V). The contribution is the whole-drift-vs-variance finding and the batch-safe evaluation, not PCA. |
| 8 | III-B Task | "Lifetimes are used only to grade the scores, to train the supervised references, and to choose normal cells for calibrating the alarms." | R9 | — | Also: they define the label threshold (Eq. 1), and the main settings were fixed after test / batch-3 AUCs had been seen: reference cycle 10 (28 Oct, before any result), 200-point grid (30 Oct) and K = 5 (4 Nov), both after batch-safe test and batch-3 AUCs existed (`R09_provenance.md`). E6: the reference cycle is the setting that matters (HUST 0.61 / 0.87 / 0.91 for reference 5 / 10 / 20). |
| 9 | III-C | "A score that only recognises batch 2 reaches an AUC of 0.86–0.90." | R17 | 0.86–0.90 → a pure batch-2 indicator gets **0.93** | 0.86–0.90 is the batch-membership AUC of the N = 10 detectors on drift statistics (Sec. V-A), not of a batch-only score (E1, Table I). The macro in v3 still shows 0.86–0.90 (the quantity v2 actually computed). |
| 10 | IV-B | "The first shape explains 95.9 % … the second (4.0 %) is a shift of the voltage plateau between 3.2 and 3.0 V" | R11, R26 | PC1–PC5: 95.9 / 4.0 / 0.0 / 0.0 / 0.0 % → with the six corrupt curves replaced **95.9 / 2.3 / 1.0 / 0.6 / 0.1 %** (E6) | Two corrupt training curves (b1c21 cycle 13, b1c3 cycle 12; up to 41 Ah) hold 99.9 % of the PCA's sum of squares (R13 §1c). PC1 ↔ capacity loss is solid (ρ −0.94 pooled, −0.99 within cell, both PCAs). **PC2 ↔ plateau shift is not robust:** ρ 0.71 with the main PCA but 0.26 with the cleaned one (E11, Fig. 3). Do not attribute PC2 to LAM without stronger evidence; R26 citations are the authors' task. |
| 11 | IV-B | "s_N ranks cells exactly as the total drift size … PCA … keeps the uniform shift of the curve, which matters on HUST" | R6 | ρ = 1.00 (unchanged at 2 decimals) | The plain norm keeps the shift too and scores identically on HUST (0.87 / 0.93 / 0.89 at N = 100 / 150 / 200; E5). So the shift is kept by the norm, not specifically by PCA. Also in Discussion ("PCA's role is … to keep the shift by construction") and Limitations ("PCA adds robustness and readability"): E5 shows no robustness gain over the norm either. |

## Results

| # | Where | Sentence | R | Old → new | Why |
|---|---|---|---|---|---|
| 12 | V-A | "the supervised model's test-set within-batch rank correlation drops to 0.23–0.40 **at every N**" | R17 | 0.23–0.40 → **0.23–0.37** (N = 40, 60, 100; v2 included N = 80 = 0.40) | At N = 10 it is 0.18 and at N = 20 −0.07, so "at every N" is not true. |
| 13 | V-B | "from 40 cycles, long-lived cells sit farther from the centre of the data than short-lived ones (average distance 3.64 against 3.20) …" | R18 | 3.64 vs 3.20 (unchanged; training cells, N = 40, label life < 550) | **Not supported.** v2's own comparison: Mann–Whitney p = 0.43. On test and validation (batch-safe label, N = 40/60/100) no difference is significant (all p_Holm = 1.0) and the direction varies (rank-biserial −0.25 to +0.27). Space: 15 early-cycle features standardised with training mean/SD, Euclidean distance to the training mean (E9, Fig. 9). Two extreme test cells are caused by corrupt capacity values (E12). |
| 14 | V-C | "our model is better than Isolation Forest, LOF, Mahalanobis distance and capacity fade by 0.28 to 0.39 AUC at 40 and 60 cycles; all … significant … except Mahalanobis at 60 cycles (p = 0.066)" | R2 | p = 0.066 → **0.052** | Same conclusion; keep the abstract consistent (#3). |
| 15 | V-C | "Against the supervised model the gap at 40 and 60 cycles is +0.16 to +0.22, but not significant." | R3, R19 | not significant → **significant at N = 40 (p_Holm 0.046)**, not at N = 60 (0.291) | Add Severson's elastic-net models (#5). |
| 16 | V-C | "A logistic regression on our five PCA amounts needs all 41 training labels to match … (0.83, 0.89, 0.91 and 0.97 with 6, 10, 20 and 41 labels …)" | R3 | 0.83 / 0.89 / 0.91 / 0.97 → **0.87 / 0.85 / 0.90 / 0.97** | Only the random draws of the labelled cells changed (seed 0 → 2027): the curve is not monotone and not stable with 30 draws. Severson's supervised models with 41 labels reach 0.84–0.98 on test and 0.79–0.91 on validation from N = 40 (E4). |
| 17 | V-C | "The standard detectors fail because short-lived cells are alike while long-lived cells are spread out, so the outliers are mostly long-lived cells" | R15, R18 | — | E9 does not support the outlier explanation (#13). E3 supports a related point: detectors given exactly our input (raw ΔQ_N or z_N) still fail on validation (0.23–0.53) and HUST (≤ 0.64), so "distance from other cells" ≠ "own drift". |
| 18 | V-D | "the best is **Holt smoothing on capacity** (0.78 at 40 cycles …)" | R16 | v2: Holt-capacity 0.81 → tuned: **Kalman-capacity 0.78** (Holt-capacity 0.76) | Model name is now wrong (Table VII is the tuned table). |
| 19 | V-D | "Twelve of the 14 model–input pairs are significantly worse …" | R16 | nine → **twelve** (tuned; v2 settings with the same statistics: ten) | Text is consistent with Table VII; mention that settings were tuned on training cells (≤ 20 configurations, E8) and that tuning did not close the gap. |
| 20 | V-E | "Batch 3 was inspected often during development, so we needed an untouched test." | R2, R20 | — | Keep, but make the whole paper consistent: batch 3 = validation set (done in v3 text, tables and figures). |
| 21 | V-E | "The predictions … were: …" | R21 | — | Needs a public, timestamped pre-registration link (OSF / Zenodo / GitHub tag; anonymised for review). Manual step for the authors. |
| 22 | V-E | "The one failure is in our favour: … the formula falls below chance on HUST (0.28–0.31 at every N)." | R22 | — | A failed prediction is a failed prediction. The formula's sign flipped: **negated, it scores 0.69–0.72 at every N** (E10, exploratory) — better than our model up to N = 50 (0.42–0.48), worse from N = 100 (0.87). |
| 23 | V-E | "likely because HUST cells live about 2.3 times longer, so wear appears later" | R23 | 2.3 → **2.5** (median HUST / median Severson life; v2's 2.3 is not logged anywhere and matches HUST median / Severson mean = 2.34) | Detection time as a share of lifetime (E10, α = 10 %, first alarm on a 10-cycle grid): HUST median **8.1 %** (IQR 7.4–8.6 %; 20 of 20 detected), Severson test **6.2 %** (3.3–9.0 %; 8 of 12 detected). Relative timing is similar, HUST slightly later: partly supports the hypothesis. Repeated looking raises false alarms: 30 % (HUST) and 16 % (test) of normal cells are alarmed at least once on the grid. |
| 24 | V-G | "On the validation set, however, the threshold … almost never fired (at 60 cycles and a 20 % target: 1 of 10 caught)" | R1, R25 | 1 of 10 (unchanged) | Major limitation: must be in abstract and conclusion. Calibration n = 30 (p-value step 1/31 = 0.032) for Severson, 43–49 per fold for HUST (≤ 0.020); now in Fig. 8 caption and Table IX. |
| 25 | V-G | "never exceeded the target by more than **about one** percentage point" | — | "about one" → **0.5** percentage points (macro) | Number made exact; wording otherwise unchanged. |

## Discussion, limitations, conclusion, availability

| # | Where | Sentence | R | Old → new | Why |
|---|---|---|---|---|---|
| 26 | VI | "Distance-based detectors measure difference from other cells in any direction, and in this data the most different cells are long-lived ones." | R18 | — | Second half not supported (E9, #13). |
| 27 | VII | "so AUC intervals are about ±0.15" | — | ±0.15 → **±0.17** (median half-width of our CIs, N ≥ 40, test and validation) | Number made exact. Add R27 items (single chemistry and cell model, single reference cycle — E6 shows it matters, batch 3 doubles as validation, no runtime/cost figures). |
| 28 | IX | "Scoring the whole self-referenced drift … with a label-free PCA drift model flags short-lived cells from 40 cycles with an AUC of 0.94–0.96" | R6, R28 | 0.94–0.96 (unchanged) | Conclusion repeats the abstract; end with the take-home message and the main limitation (threshold must be recalibrated per batch). |
| 29 | IX | "It beats standard anomaly detectors, beats seven standard time-series models on the test set and ties the best of them on the validation set" | R2, R16, R20 | — | See #3, #4. |
| 30 | IX | "matches a supervised model trained on all labels" | R3, R19 | — | See #5. |
| 31 | Data availability | "Our code, the pre-registration file and the commit history are kept in our project repository." | R21, R29 | — | Give the anonymised URL (anonymous.4open.science) and the public pre-registration link. Manual step. |

## Places where a new baseline or variant is close to, or above, our model (not flagged sentences, but the text should mention them)

| Result | Where | Numbers |
|---|---|---|
| Severson discharge elastic net (supervised) | Table III, validation | 0.90 / 0.91 / 0.86 vs ours 0.79 / 0.80 / 0.78 (N = 40 / 60 / 100); n.s. |
| Severson discharge, capacity glitches cleaned | Table XIII, test | 0.95 / 0.98 / 0.97 vs ours 0.94 / 0.96 / 0.96 |
| Drift formula / Severson variance | Table III, test N = 100 | 0.98 vs ours 0.96 (bold) |
| Severson full | Table III, test N = 60; validation N = 100 | 0.98 vs 0.96; 0.87 vs 0.78 |
| Holt smoothing on capacity (v2 settings) | Table III, validation N = 20 | 0.59 vs ours 0.50 (bold) |
| Tuned DTW on capacity | Table VII, validation | 0.82 vs ours 0.79 / 0.80 at N = 40 / 60; n.s. |
| Tuned Holt on capacity | E8, test N = 100 | 0.94 vs ours 0.96 |
| Uniform shift, signed (exploratory) | Table V / E5 | HUST N = 50: 0.75 vs ours 0.48; validation N = 20: 0.80 vs 0.50 |
| Uniform shift, magnitude (exploratory) | E5 | HUST N = 50: 0.64 vs 0.48, **significantly above ours** after Holm |
| Negated drift formula (exploratory) | E10 | HUST: 0.69–0.72 at every N; above ours for N ≤ 50 |
| Isolation Forest on 5 drift statistics, label q = 0.10 (exploratory) | Table XI / E7 | HUST N = 100: 0.82 vs ours 0.83 |
| Reference cycle 20 (ablation) | Table VI | HUST N = 100: 0.91 vs main 0.87; reference 5: 0.61 |
| Reference cycle 5 (ablation) | Table VI | validation N = 40: 0.86 vs main 0.79 |
