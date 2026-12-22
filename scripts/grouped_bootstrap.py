"""Paired visual-group bootstrap reported in the paper, from the saved test predictions.

Resamples the 127 whole visual groups jointly for both models (10,000 replicates, seed 2026).
Macro-F1 always uses the fixed 28 labels, with an undefined F1 set to zero. This is the method of
notebooks/TurathAI_Conference_Revision_Colab.ipynb and gives the paper's 0.118 [0.058, 0.216].
    python scripts/grouped_bootstrap.py [predictions.csv] [output.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PREDICTIONS = REPO / "results/final/colab_step26/P3R_test_predictions_v2.csv"
CLASSES, REPLICATES, SEED = 28, 10_000, 2026


def scores(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Macro-F1 and accuracy for a stack of confusion matrices (n, classes, classes)."""
    diag = np.diagonal(confusion, axis1=1, axis2=2)
    denom = confusion.sum(1) + confusion.sum(2)
    f1 = np.divide(2 * diag, denom, out=np.zeros(denom.shape), where=denom != 0)
    return f1.mean(1), diag.sum(1) / confusion.sum((1, 2))


def main() -> None:
    d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else PREDICTIONS)
    groups, idx = np.unique(d["visual_group"], return_inverse=True)
    n = len(groups)
    weights = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=REPLICATES)

    observed, resampled = {}, {}
    for model in ("dl1", "svm"):
        per_group = np.zeros((n, CLASSES, CLASSES), dtype=np.int64)
        np.add.at(per_group, (idx, d["class_id"], d[f"{model}_pred_id"]), 1)
        full = scores(per_group.sum(0, keepdims=True))
        confusion = (weights @ per_group.reshape(n, -1)).reshape(-1, CLASSES, CLASSES)
        for metric, value, draws in zip(("macro_f1", "accuracy"), full, scores(confusion)):
            observed[f"{model}_{metric}"], resampled[f"{model}_{metric}"] = value[0], draws
    missing = int(((confusion.sum(2) > 0).sum(1) < CLASSES).sum())
    for metric in ("macro_f1", "accuracy"):
        for store in (observed, resampled):
            store[f"paired_difference_{metric}"] = store[f"dl1_{metric}"] - store[f"svm_{metric}"]

    out = pd.DataFrame([{"metric": m, "observed": observed[m], "lower_95": np.quantile(v, 0.025),
                         "upper_95": np.quantile(v, 0.975), "groups": n, "replicates": REPLICATES,
                         "replicates_missing_true_classes": missing} for m, v in resampled.items()])
    print(out.round(3).to_string(index=False))
    if len(sys.argv) > 2:
        out.to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
