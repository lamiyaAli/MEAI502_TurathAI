# Final results

Written by the scripts in `src/turath/` (or Steps 26A-26H of the notebook). Commit every CSV, JSON and PNG
here; models (`models/`) and cached features are git-ignored.

| File | Written by | Used for |
|---|---|---|
| cv_all_trials.csv, cv_best_per_model.csv | classical | ladder, feature ablation |
| classical_per_class_oof.csv, classical_holdout_val.csv | classical | per-class P/R, same-split comparison |
| dl_runs.csv, dl_per_class_val.csv, dl_config.json | deep | DL-1/2/3 mean ± std, augmentation / fine-tuning ablation |
| protocol_v2.json, test_results.csv, test_predictions.csv, test_report_*.csv | evaluate_test | one-time test |
| cost_table.csv, cost_hardware.json | cost | cost table |
| error_pairs_*.csv, error_examples_*.png, error_by_group.csv, models_agree.csv | errors | error analysis |
| ladder.csv, ablation.csv | summarize | paper, slides, website |
