#!/usr/bin/env bash
# Phase 0.2: re-run the EXISTING pipeline (src/ at the current commit) in a sandbox, so that nothing
# under results/ or data/processed/ is overwritten (revision ground rule 7).
#
# The sandbox gets a copy of src/ and read-only symlinks to the raw data (pickles, .mat files, HUST).
# data/processed/ is NOT copied: every intermediate file is regenerated from the pickles.
# The .mat -> pickle conversion (prepare_data.py) is skipped because the pickles already exist.
#
# Usage (from the project root):
#   bash revision/reproduce_pipeline.sh <sandbox_dir>
# Outputs:
#   <sandbox_dir>/results/*        everything the original scripts write
#   <sandbox_dir>/logs/<step>.txt  console output of every script, with run time
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BOX="${1:?usage: reproduce_pipeline.sh <sandbox_dir>}"
mkdir -p "$BOX"/data/processed "$BOX"/results "$BOX"/logs
rm -rf "$BOX/src"
cp -r "$ROOT/src" "$BOX/src"
cp "$ROOT/splits.json" "$BOX/splits.json"
for d in pickles raw hust; do ln -sfn "$ROOT/data/$d" "$BOX/data/$d"; done

cd "$BOX"
run() {
  local name="$1" script="$2"
  echo "[$(date +%H:%M:%S)] $name: python src/$script"
  { echo "# Output of: python src/$script"; echo "# Run on: $(date '+%Y-%m-%d %H:%M')"; echo;
    /usr/bin/time -f "[elapsed %es, peak RAM %MKB]" python "src/$script"; } > "logs/$name.txt" 2>&1
}
run step01_make_labels    make_labels.py
run step03_features       features.py
run step04_baselines      run_baselines.py
run step05_feature_check  feature_check.py
run step07_check_n10      check_n10.py
run step09_make_curves    make_curves.py
run step10_trajectory     trajectory.py
run step11_latent_drift   latent_drift.py
run step12_shape_labels   shape_labels.py
run step13_14_compare     compare.py
run step15c_hust_curves   hust_curves.py
run step17_hust_score     hust_score.py
run step18_why_drift      why_drift.py
run step19_alarms         alarms.py
run step20_ts_models      ts_models.py
echo "[$(date +%H:%M:%S)] done"
