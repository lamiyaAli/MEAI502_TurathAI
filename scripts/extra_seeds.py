"""Ten training seeds for the three MobileNetV2 versions (feedback of 29 Dec 2026, item 3).

Uses the same code and settings as turath.deep; only the list of seeds is longer. The list
was fixed before any run: the three seeds of the paper plus 1 to 7. Scores are on the 441
validation crops. The test crops are not loaded and no model is chosen here.
Each finished run is saved, so the script continues after a disconnect.
    TURATH_RESULTS_DIR=<folder> PYTHONPATH=src python scripts/extra_seeds.py
Outputs: seeds_runs.csv, seeds_summary.csv, seeds_differences.csv
"""
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from turath.common import REPO, load_config, load_split
from turath.deep import CONFIGS, build_model, fit, make_dataset, short, unfreeze_top

SEEDS = [42, 123, 2026, 1, 2, 3, 4, 5, 6, 7]
PAIRS = [("DL-3", "DL-1"), ("DL-2", "DL-1"), ("DL-3", "DL-2")]


def save(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def train_and_score(cfg, train_df, val_df, choice, seed, class_weight):
    """One run, in the same order as turath.deep."""
    d, size, n = cfg["deep"], tuple(cfg["data"]["image_size"]), cfg["data"]["num_classes"]
    y_train, y_val = train_df["class_id"].to_numpy(int), val_df["class_id"].to_numpy(int)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    start = time.time()
    train_ds = make_dataset(train_df, y_train, size, d["batch_size"], True, seed)
    val_ds = make_dataset(val_df, y_val, size, d["batch_size"], False, seed)
    model, backbone = build_model(cfg, choice["augment"], seed)
    head_epochs = fit(model, train_ds, val_ds, d["head_lr"], d["head_epochs"], d["patience"], class_weight)
    tune_epochs = 0
    if choice["fine_tune"]:
        unfreeze_top(backbone, d["unfreeze_from"])
        tune_epochs = fit(model, train_ds, val_ds, d["fine_tune_lr"], d["fine_tune_epochs"], d["patience"], class_weight)
    pred = model.predict(val_ds, verbose=0).argmax(axis=1)
    return {"Validation Accuracy": accuracy_score(y_val, pred),
            "Validation Macro-F1": f1_score(y_val, pred, average="macro", labels=np.arange(n), zero_division=0),
            "Head epochs": head_epochs, "Fine-tune epochs": tune_epochs,
            "Training seconds": time.time() - start}


def paired_interval(diff):
    """Mean, SD and 95% t interval of the paired seed differences."""
    diff = np.asarray(diff, float)
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return diff.mean(), diff.std(ddof=1), diff.mean() - half, diff.mean() + half


def main():
    cfg = load_config(REPO / "configs" / "config.yaml")
    out = cfg["paths"]["results_dir"]
    path = out / "seeds_runs.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["Model"], r["Seed"]) for r in rows}
    dev = load_split(cfg, ("train", "val"))
    train_df, val_df = dev[dev["split"] == "train"], dev[dev["split"] == "val"]
    y = train_df["class_id"].to_numpy(int)
    weights = compute_class_weight("balanced", classes=np.arange(cfg["data"]["num_classes"]), y=y)
    class_weight = {i: float(v) for i, v in enumerate(weights)}

    for seed in SEEDS:
        for name, choice in CONFIGS.items():
            if (short(name), seed) in done:
                continue
            row = {"Model": short(name), "Seed": seed,
                   **train_and_score(cfg, train_df, val_df, choice, seed, class_weight)}
            rows.append(row)
            save(pd.DataFrame(rows), path)
            print(f"RUN {len(rows)}/{len(SEEDS) * len(CONFIGS)}  {short(name)} seed {seed}: "
                  f"macro-F1 {row['Validation Macro-F1']:.4f}", flush=True)

    wide = pd.DataFrame(rows).pivot(index="Seed", columns="Model", values="Validation Macro-F1").loc[SEEDS]
    summary = wide.agg(["mean", "std", "min", "max"]).T.rename_axis("Model").reset_index()
    save(summary, out / "seeds_summary.csv")
    differences = []
    for label, seeds in (("first 3 seeds", SEEDS[:3]), ("all 10 seeds", SEEDS)):
        for a, b in PAIRS:
            diff = (wide[a] - wide[b]).loc[seeds]
            mean, sd, low, high = paired_interval(diff)
            differences.append({"Comparison": f"{a} minus {b}", "Seeds": label, "Mean": mean, "SD": sd,
                                "95% low": low, "95% high": high, "Runs at or above +0.05": int((diff >= .05).sum())})
    differences = pd.DataFrame(differences)
    save(differences, out / "seeds_differences.csv")
    print("\nValidation macro-F1 per seed"); print(wide.round(4).to_string())
    print("\nMean and spread over 10 seeds"); print(summary.round(4).to_string(index=False))
    print("\nPaired differences"); print(differences.round(4).to_string(index=False))
    print("\nThe interval shows variation between training runs on one split, not variation between photographs.")
    print("Test split not used.")


if __name__ == "__main__":
    main()
