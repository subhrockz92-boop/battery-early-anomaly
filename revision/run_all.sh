#!/usr/bin/env bash
# Reproduce every revision result, table, figure, numbers.tex and the paper from the raw data, in one command.
#
# Usage (from the project root):
#   bash revision/run_all.sh            # everything (about 45 min on 12 CPU threads)
#   SKIP_V2_CHECK=1 bash revision/run_all.sh   # skip step 2 (re-run of the v2 pipeline in a sandbox, ~15 min)
#   SKIP_PAPER=1 bash revision/run_all.sh      # do not compile the PDF (needs Tectonic or TeX Live)
#
# Needs the raw data (not in the repository, ~20 GB; see README / release/anonymous/README.md):
#   data/raw/*.mat   Severson et al. (2019), 3 batch files       data/hust/**/*.pkl   HUST, 77 cell files
# Step 1 converts the .mat files to pickles (data/pickles/) unless they already exist.
#
# Steps
#   1  data preparation with the v2 code: pickles, labels, features, 200-point curves, HUST curves
#   2  (check) re-run the whole v2 pipeline in a sandbox and compare with the v2 paper (Phase 0.2)
#   3  R00: every v2 result into the registry
#   4  E1-E12
#   5  tables, number macros, figures, consistency check
#   6  paper/main.pdf
# Console output of every step: results/revision/run_all_logs/<step>.txt
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=results/revision/run_all_logs
mkdir -p "$LOG"
step() {
  local name="$1"; shift
  local t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] $name: $*"
  "$@" > "$LOG/$name.txt" 2>&1 || { echo "FAILED: $name (see $LOG/$name.txt)"; exit 1; }
  echo "           done in $(( $(date +%s) - t0 )) s"
}

# 1 -- data preparation (v2 code; writes data/ and, for make_curves / hust_curves, two figures in results/)
step 01_prepare_data   python src/prepare_data.py
step 02_make_labels    python src/make_labels.py
step 03_features       python src/features.py
step 04_make_curves    python src/make_curves.py
step 05_hust_curves    python src/hust_curves.py

# 2 -- reproduction check of the v2 paper (sandbox; never writes to results/ except the comparison CSVs)
if [ "${SKIP_V2_CHECK:-0}" != "1" ]; then
  BOX="$(mktemp -d)/repro"          # set TMPDIR to choose where the sandbox goes
  step 06_v2_pipeline    bash revision/reproduce_pipeline.sh "$BOX"
  step 07_v2_compare     python revision/compare_reproduction.py "$BOX"
fi

# 3, 4 -- registry and experiments (cached inputs are rebuilt in data/processed/revision/)
rm -rf data/processed/revision
step 10_r00            python revision/r00_paper_v2.py
step 11_e01            python revision/e01_confound.py
step 12_e04            python revision/e04_severson_elasticnet.py
step 13_e02            python revision/e02_table1_ci.py
step 14_e03            python revision/e03_detectors_dq.py
step 15_e05            python revision/e05_norm_components.py
step 16_e06            python revision/e06_ablation.py
step 17_e07            python revision/e07_label_sensitivity.py
step 18_e08            python revision/e08_timeseries_tuned.py
step 19_e09            python revision/e09_distance.py
step 20_e10            python revision/e10_alarms.py
step 21_e11            python revision/e11_components_physical.py
step 22_e12            python revision/e12_qd_glitch_fairness.py

# 5, 6 -- paper assets and PDF
step 30_assets         bash revision/build_paper_assets.sh
if [ "${SKIP_PAPER:-0}" != "1" ]; then
  TECTONIC="${TECTONIC:-$HOME/miniconda3/envs/texenv/bin/tectonic}"
  step 31_paper        bash -c "cd paper && '$TECTONIC' -X compile main.tex"
fi
echo "[$(date +%H:%M:%S)] all done; check_numbers: $(tail -1 "$LOG/30_assets.txt")"
