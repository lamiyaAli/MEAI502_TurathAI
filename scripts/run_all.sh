#!/usr/bin/env bash
# Re-run the full study from the saved split. Run from the repo root:
#   bash scripts/run_all.sh [config]
# Needs the CHINTEXDB-PERU28 images under data/raw/ (see data/README.md) and a GPU for step 4.
#
# Outputs go to results/rerun/, so the published results in results/final/ (the numbers in the
# paper) are never overwritten. Use another folder with: RESULTS_DIR=results/rerun2 bash scripts/run_all.sh
set -euo pipefail
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
CFG=${1:-configs/config.yaml}
export TURATH_RESULTS_DIR=${RESULTS_DIR:-results/rerun}
if [ -e "$TURATH_RESULTS_DIR/test_results.csv" ]; then
  echo "$TURATH_RESULTS_DIR already holds a finished run, and the test split is evaluated once per run." >&2
  echo "Choose a new folder, for example: RESULTS_DIR=results/rerun2 bash scripts/run_all.sh" >&2
  exit 1
fi
echo "Results folder: $TURATH_RESULTS_DIR"
python -m turath.make_crops    --config "$CFG"   # 1. rebuild 2,799 crops from the saved split
python -m turath.features      --config "$CFG"   # 2. HOG / colour / LBP for train+val
python -m turath.classical     --config "$CFG"   # 3. 5 models x 2 feature sets, grouped 5-fold CV
python -m turath.deep          --config "$CFG"   # 4. MobileNetV2 DL-1/2/3 x 3 seeds (GPU)
python -m turath.evaluate_test --config "$CFG"   # 5. test evaluation, once per results folder (guarded)
python -m turath.cost          --config "$CFG"   # 6. cost table
python -m turath.errors        --config "$CFG"   # 7. error analysis figures
python -m turath.summarize     --config "$CFG"   # 8. summary tables of this run

# 9. Saudi pilot (optional): needs data/raw/SaudiMotifs from the Saudi collection notebook,
#    or set saudi.dataset_root in the config to its Drive path. Re-run summarize afterwards.
if [ -f "$(python - <<PY
import yaml; c=yaml.safe_load(open("$CFG")); print(c["saudi"]["dataset_root"])
PY
)/classes_name.yaml" ]; then
  python -m turath.saudi_pilot --config "$CFG"
  python -m turath.summarize   --config "$CFG"
else
  echo "Saudi dataset not found; skipping the pilot."
fi

python scripts/compare_with_published.py "$TURATH_RESULTS_DIR"   # 10. this run next to the paper
