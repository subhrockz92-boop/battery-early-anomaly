#!/usr/bin/env bash
# Build the paper: regenerate tables, number macros and figures from results/revision/*.csv, check them, compile.
# Usage (from the project root):  bash paper/build.sh
# Compiler: Tectonic (conda env "texenv": conda create -n texenv -c conda-forge tectonic). pdflatex + bibtex
# also work:  cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
set -euo pipefail
cd "$(dirname "$0")/.."
bash revision/build_paper_assets.sh
TECTONIC="${TECTONIC:-$HOME/miniconda3/envs/texenv/bin/tectonic}"
cd paper
"$TECTONIC" -X compile main.tex
echo "Built paper/main.pdf"
