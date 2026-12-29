# Ten seeds and corrected DL-1 timing (29 December 2026)

Lamiya ran [`TurathAI_Seeds_and_Timing_Colab.ipynb`](../../notebooks/TurathAI_Seeds_and_Timing_Colab.ipynb) on the original images in Colab
(code commit `52abd49`, TensorFlow 2.22.0, Keras 3.15.1). The tables here were copied from the notebook's saved output, so they have its printed precision.
Only training and validation crops were used. The test crops were not opened, and the selected models and the numbers in `results/final/` did not change.

## Ten seeds (validation macro-F1)

| Version | Mean | SD |
|---|---|---|
| DL-1 frozen | 0.678 | 0.016 |
| DL-2 + augmentation | 0.664 | 0.012 |
| DL-3 + fine-tuning | 0.673 | 0.013 |

| Paired difference | Mean | 95% t interval |
|---|---|---|
| DL-3 minus DL-1 | -0.005 | -0.021 to 0.011 |
| DL-2 minus DL-1 | -0.014 | -0.032 to 0.003 |
| DL-3 minus DL-2 | +0.009 | 0.003 to 0.016 |

No run reached the expected gain of 0.05 over DL-1. The intervals describe variation between training runs on one split, not between photographs.
The seeds are 42, 123, 2026 (first study) and 1 to 7. The seven extra seeds were added after the final test.
With the first three seeds alone, this run gives -0.096 to 0.083; the first study gave -0.091 to 0.080. GPU training is not exactly repeatable.

## CPU time

The DL-1 file saved after GPU training had `jit_compile=True` stored in it, which is slow on a CPU. The corrected file has the same weights with the setting off.

| DL-1 file | ms per crop |
|---|---|
| Original | 46.43 |
| Corrected | 10.93 |

Both files predict the same class on all 441 validation crops. `cpu_timing.csv` has all 13 models from the same session (two-core Intel Xeon, 2.00 GHz); DL-1 took 11.20 ms there.
The original file had taken 93.45 ms in the session of 17 December, so compare timings only within one session.

## Files

`seeds_runs.csv`, `seeds_summary.csv`, `seeds_differences.csv`, `dl1_correction.csv`, `cpu_timing.csv`, and `fig_f1_vs_cpu_time.pdf` (made by `scripts/plot_f1_vs_cpu_dec29.py`).
