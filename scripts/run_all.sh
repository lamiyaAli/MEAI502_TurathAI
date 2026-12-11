#!/usr/bin/env bash
# Re-run the full study from the saved split. Run from the repo root.
# Needs the CHINTEXDB-PERU28 images under data/raw/ (see data/README.md) and a GPU for step 4.
set -euo pipefail
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
CFG=${1:-configs/config.yaml}
python -m turath.make_crops    --config "$CFG"   # 1. rebuild 2,799 crops from the saved split
python -m turath.features      --config "$CFG"   # 2. HOG / colour / LBP for train+val
python -m turath.classical     --config "$CFG"   # 3. 5 models x 2 feature sets, grouped 5-fold CV
python -m turath.deep          --config "$CFG"   # 4. MobileNetV2 DL-1/2/3 x 3 seeds (GPU)
python -m turath.evaluate_test --config "$CFG"   # 5. ONE-TIME test evaluation (guarded)
python -m turath.cost          --config "$CFG"   # 6. cost table
python -m turath.errors        --config "$CFG"   # 7. error analysis figures
python -m turath.summarize     --config "$CFG"   # 8. tables for paper + website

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
