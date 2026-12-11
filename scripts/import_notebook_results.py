"""Map the notebook's Step 26 outputs (P3_Results/P3_revision/, copied as-is into
results/final/colab_step26/) to the file names the src/turath scripts write, so that
`python -m turath.summarize` can build the paper tables and website numbers.
Only renames files and columns; no number is changed.
    python scripts/import_notebook_results.py
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "results" / "final" / "colab_step26"
OUT = REPO / "results" / "final"

pd.read_csv(SRC / "P3R_cv_best_per_model.csv").to_csv(OUT / "cv_best_per_model.csv", index=False)
pd.read_csv(SRC / "P3R_cv_all_trials.csv").to_csv(OUT / "cv_all_trials.csv", index=False)
pd.read_csv(SRC / "P3R_classical_holdout_validation.csv").to_csv(OUT / "classical_holdout_val.csv", index=False)
pd.read_csv(SRC / "P3R_classical_per_class_oof.csv").to_csv(OUT / "classical_per_class_oof.csv", index=False)
runs = pd.read_csv(SRC / "P3R_mobilenetv2_runs.csv")
runs["Training seconds"] = runs["Minutes"] * 60
runs.to_csv(OUT / "dl_runs.csv", index=False)
pd.read_csv(SRC / "P3R_mobilenetv2_per_class_val.csv").to_csv(OUT / "dl_per_class_val.csv", index=False)
pd.read_csv(SRC / "P3R_test_results_v2.csv").to_csv(OUT / "test_results.csv", index=False)
cost = pd.read_csv(SRC / "P3R_cost_table.csv").rename(columns={
    "Inference (ms / crop, model only)": "Inference (ms/crop)",
    "Feature extraction (ms / crop)": "Feature extraction (ms/crop)"})
cost.to_csv(OUT / "cost_table.csv", index=False)
print("Imported notebook results into", OUT)
