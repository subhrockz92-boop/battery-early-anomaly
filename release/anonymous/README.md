# Code and results for "Self-referenced discharge-curve drift for early detection of short-lived lithium-ion cells"

Anonymised package for review. It contains all code, the pre-registration file, every result as CSV, and the
generated tables and figures. The data are public and must be downloaded separately (about 20 GB).

## Contents

| Path | What it is |
|---|---|
| `src/` | Original analysis code (steps 0–20 of the project): data preparation, baselines, the PCA drift model, HUST scoring, alarms, time-series models |
| `revision/` | Revision code: shared statistics (`stats.py`), results registry, experiments E1–E12, table / figure / macro generators, consistency check, `run_all.sh` |
| `HYPOTHESES.md` | The pre-registration of the HUST test, byte for byte as committed before any HUST score was computed (commit `71d49c2`) |
| `splits.json` | The 41 / 43 / 40 cell split of Severson et al. (training / test / validation = batch 3) |
| `requirements.txt` | Exact package versions (Python 3.11.15) |
| `results/revision/` | Every result as a tidy CSV (columns `experiment, method, input, dataset, split, N, metric, value, ci_low, ci_high, p_holm, notes, …`) |
| `paper_assets/` | Tables (`.tex`), figures (`.pdf`) and number macros (`numbers.tex`) exactly as used in the paper, each with a manifest that records which CSV rows it came from |

## Setup

```
python3.11 -m venv venv && . venv/bin/activate
pip install -r requirements.txt     # torch: the CPU build is enough (see the comment in the file)
```

Data (not included):

| Dataset | Source | Put it in |
|---|---|---|
| Severson et al. (2019), 3 batch files (`*.mat`) | https://data.matr.io/1 | `data/raw/` |
| HUST (Ma et al. 2022), 77 cell files (`*.pkl`) | Mendeley Data, doi 10.17632/nsc7hnsg4s.2 | `data/hust/` (any subfolder) |

## Reproduce everything

```
bash revision/run_all.sh                      # about 45 min on 12 CPU threads, peak RAM about 4.5 GB
```

The first step converts the `.mat` files to pickles (several hours the first time; skipped when `data/pickles/`
exists). Then: labels, features and curves with the original code; a re-run of the original pipeline in a
sandbox that checks every number of the interim paper (step 2, `SKIP_V2_CHECK=1` to skip it); the registry
of the original results (R00); experiments E1–E12; and the tables, macros and figures. The last step,
`revision/check_numbers.py`, recomputes every table value, every macro and the source hash of every figure
from the CSVs and fails on any mismatch. Console output of each step: `results/revision/run_all_logs/`.

All random steps of the revision use seed 2027; the original models keep their own seeds (0). Confidence
intervals: 2,000 bootstrap resamples within each batch; paired tests: 20,000; Holm correction within each table.

## Where each result comes from

| Paper item (LaTeX label) | Script | CSV in `results/revision/` |
|---|---|---|
| Table "batch confound" (`tab:confound`), figure `fig_e1_confound` | `revision/e01_confound.py` | `E1_confound.csv` |
| Table "main results" (`tab:main`) | `revision/e02_table1_ci.py` (uses E4) | `E2_table1_ci.csv` |
| Table "detectors on the same input" (`tab:detectors`) | `revision/e03_detectors_dq.py` | `E3_detectors_dq.csv` |
| Severson et al. elastic-net rows of `tab:main` | `revision/e04_severson_elasticnet.py` | `E4_severson_elasticnet.csv`, `E4_severson_features.csv` |
| Table "what carries the signal" (`tab:signal`) | `revision/e05_norm_components.py` | `E5_norm_components.csv` |
| Table "ablation" (`tab:ablation`) | `revision/e06_ablation.py` | `E6_ablation.csv` |
| Tables "label counts / label sensitivity" (`tab:counts`, `tab:labelsens`) | `revision/e07_label_sensitivity.py` | `E7_label_sensitivity.csv` |
| Table "time-series models" (`tab:ts`) and v2 settings (`tab:ts_v2`) | `revision/e08_timeseries_tuned.py` | `E8_timeseries_tuned.csv`, `E8_chosen_configs.json` |
| Figure `fig_e9_distance` | `revision/e09_distance.py` | `E9_distance.csv` |
| Table "alarms" (`tab:alarms`), detection time | `revision/e10_alarms.py` | `E10_alarms.csv`, `E10_detection_time.csv` |
| Figure `fig_e11_components` | `revision/e11_components_physical.py` | `E11_components_physical.csv`, `E11_points.csv` |
| Table "fairness check" (`tab:glitch`) | `revision/e12_qd_glitch_fairness.py` | `E12_qd_glitch_fairness.csv` |
| Table "features" (`tab:features`), Table "pre-registered predictions" (`tab:prereg`), Figs. 2–6, every number in the text | `revision/r00_paper_v2.py` (original code, original HUST seeds) | `R00_v2.csv`, `R00_v2_pca_components.csv` |
| Reproduction of the interim paper (278 numbers) | `revision/reproduce_pipeline.sh`, `revision/compare_reproduction.py` | `baseline_reproduction.csv`, `baseline_reproduction_files.csv` |

Tables are written by `revision/make_tables.py`, figures by `revision/make_figures.py`, text macros by
`revision/make_numbers.py`; `bash revision/build_paper_assets.sh` runs the three and the check.
Interpolation and smoothing details: `results/revision/R13_method_details.md`.

## Pre-registration

`HYPOTHESES.md` fixed the HUST curve, label, settings and predictions H1–H5 before any HUST score was computed.
The pre-registered results are recomputed by `revision/r00_paper_v2.py` with the original random stream and are
labelled "pre-registered" in the CSVs; every other HUST analysis is labelled "exploratory (not pre-registered)".
