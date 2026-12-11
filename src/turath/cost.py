"""Cost table: model size, training time and inference time for every model.

Classical: best config of each family/feature set refitted on train, fit timed;
size = pickled pipeline; inference = ms per crop on the 441 val crops (features
precomputed; feature extraction timed separately). Deep: parameter count and
.keras size of the seed-42 model; training time = mean over seeds from dl_runs.csv;
inference = ms per crop on val incl. image decoding. Run in ONE runtime.
    python -m turath.cost --config configs/config.yaml
Outputs: cost_table.csv, cost_hardware.json
"""
from __future__ import annotations

import os
import pickle
import platform
import time

import numpy as np
import pandas as pd

from .classical import build_best
from .common import load_config, load_split, parse_args, save_json
from .features import FeatureExtractor, load_dev_features


def median_time(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    out, reps = cfg["paths"]["results_dir"], cfg["evaluation"]["timing_repeats"]
    F = load_dev_features(cfg)
    dev = load_split(cfg, ("train", "val"))
    fx = FeatureExtractor(cfg)
    sample = dev.loc[dev["split"] == "val", "crop_path"].tolist()[:100]
    feat_ms = {fs: 1000 * median_time(lambda fs=fs: fx.transform(sample, fs), reps) / len(sample)
               for fs in cfg["classical"]["feature_sets"]}

    rows = []
    best = pd.read_csv(out / "cv_best_per_model.csv")
    for _, row in best[best["Model"] != "Dummy (Most Frequent)"].iterrows():
        X = F["sets"][row["Features"]]
        m = build_best(cfg, row)
        t0 = time.perf_counter(); m.fit(X[F["is_train"]], F["y"][F["is_train"]]); fit_s = time.perf_counter() - t0
        Xv = X[F["is_val"]]
        rows.append({"Model": f"{row['Features']} + {row['Model']}",
                     "Size (MB)": len(pickle.dumps(m)) / 1e6, "Parameters": np.nan,
                     "Training time (s)": fit_s,
                     "Inference (ms/crop)": 1000 * median_time(lambda: m.predict(Xv), reps) / len(Xv),
                     "Feature extraction (ms/crop)": feat_ms[row["Features"]]})

    hardware = {"machine": platform.machine(), "processor": platform.processor(),
                "cpu_count": os.cpu_count(), "gpu": []}
    runs_path = out / "dl_runs.csv"
    if runs_path.exists():
        import tensorflow as tf
        from .deep import CONFIGS, make_dataset, short
        hardware["gpu"] = [g.name for g in tf.config.list_physical_devices("GPU")]
        runs = pd.read_csv(runs_path)
        val_df = dev[dev["split"] == "val"]
        ds = make_dataset(val_df, val_df["class_id"].to_numpy(int), tuple(cfg["data"]["image_size"]),
                          cfg["deep"]["batch_size"], False, 42)
        for name in CONFIGS:
            path = out / "models" / f"{short(name)}_seed{cfg['seeds']['deep'][0]}.keras"
            m = tf.keras.models.load_model(path)
            m.predict(ds.take(1), verbose=0)  # warm-up
            r = runs[runs["Model"] == name]
            rows.append({"Model": "MobileNetV2 " + name, "Size (MB)": path.stat().st_size / 1e6,
                         "Parameters": int(m.count_params()),
                         "Training time (s)": r["Training seconds"].mean(),
                         "Inference (ms/crop)": 1000 * median_time(lambda: m.predict(ds, verbose=0), reps) / len(val_df),
                         "Feature extraction (ms/crop)": 0.0})
    pd.DataFrame(rows).to_csv(out / "cost_table.csv", index=False)
    save_json(hardware, out / "cost_hardware.json")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
