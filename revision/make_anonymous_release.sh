#!/usr/bin/env bash
# Assemble the anonymised code package in release/anonymous/ (for double-blind review, R29) and check it.
# Nothing is uploaded. Usage (from the project root): bash revision/make_anonymous_release.sh
#
# Contents: src/ (v2 code, tracked files only), revision/ (revision code), HYPOTHESES.md exactly as in the
# pre-registration commit 71d49c2, splits.json, requirements.txt (pinned), results/revision/ (CSV / JSON results and
# the method note), paper_assets/ (generated tables, figures, numbers.tex), README.md.
# Not included: data (public, ~20 GB), the paper source (author names), logs (absolute paths), git history.
# The script fails if any file contains a name, e-mail, institution, user path or git identity.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=release/anonymous
rm -rf "$OUT"
mkdir -p "$OUT/src" "$OUT/revision" "$OUT/results/revision" "$OUT/paper_assets"

git ls-files src | grep '\.py$' | while read -r f; do cp "$f" "$OUT/src/"; done
cp revision/*.py "$OUT/revision/"
for f in reproduce_pipeline.sh run_all.sh build_paper_assets.sh; do cp "revision/$f" "$OUT/revision/"; done
git show 71d49c2:HYPOTHESES.md > "$OUT/HYPOTHESES.md"          # the pre-registration, byte for byte
cp splits.json "$OUT/splits.json"
cp requirements-lock.txt "$OUT/requirements.txt"
cp results/revision/*.csv results/revision/*.json results/revision/R13_method_details.md "$OUT/results/revision/"
cp -r paper/tables paper/figures paper/numbers.tex paper/numbers.manifest.json "$OUT/paper_assets/"
cp revision/RELEASE_README.md "$OUT/README.md"
# run_all.sh in the package: paths are the same, except that the paper itself is not shipped
sed -i 's|^  step 31_paper .*|  echo "paper source not included in the anonymous package"|' "$OUT/revision/run_all.sh"

# ---- anonymity check (case-insensitive)
PATTERN='kesharwani|agarwal|anto jose|srivastava|bits pilani|birla|goa campus|gmail|@[a-z0-9-]+\.(com|in|edu)|/home/[a-z]|c:[/\\]users|subhrockz|shashwat|patni|boop'
if grep -rIniE "$PATTERN" "$OUT"; then
  echo "ANONYMITY CHECK FAILED: the lines above identify the authors"; exit 1
fi
if find "$OUT" -name ".git*" | grep -q .; then echo "ANONYMITY CHECK FAILED: git metadata present"; exit 1; fi
for f in $(find "$OUT" -name "*.pdf"); do
  if strings "$f" | grep -iqE "/Author|$PATTERN"; then echo "ANONYMITY CHECK FAILED: PDF metadata in $f"; exit 1; fi
done
cmp "$OUT/HYPOTHESES.md" <(git show 71d49c2:HYPOTHESES.md)
echo "release/anonymous: $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1); anonymity check passed"
