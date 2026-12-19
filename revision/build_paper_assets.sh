#!/usr/bin/env bash
# Regenerate every table, number macro and figure of the paper from results/revision/*.csv, then check them.
# Usage (from the project root): bash revision/build_paper_assets.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python revision/make_tables.py
python revision/make_numbers.py
python revision/make_figures.py
python revision/check_numbers.py
