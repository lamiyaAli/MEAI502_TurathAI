"""Correct the saved DL-1 file and time all 13 models again (feedback of 29 Dec 2026, item 5).

DL-1 was trained on a GPU, where Keras turned XLA compilation on (jit_compile=True) and stored
that setting in the .keras file. On a CPU the setting makes prediction slow. DL-2 and DL-3 have
augmentation layers that do not support XLA, so their files have it off.
This script saves a copy of DL-1 with the setting off and the same weights, checks that the
predictions agree, and times every model on the same CPU, using the method of 17 December: median of
5 repeats, 3 rounds in a changing order, lowest round. Only train and validation crops are used.
    TURATH_RESULTS_DIR=<folder> PYTHONPATH=src python scripts/time_corrected_dl1.py <folder of the saved models>
Outputs: models/DL-1_seed42_corrected.keras, dl1_correction.csv, cpu_timing.csv, cpu_hardware.json
"""
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # hide the GPU before TensorFlow is loaded

import numpy as np
import pandas as pd
import tensorflow as tf

from turath.classical import build_best
from turath.common import PUBLISHED, REPO, load_config, load_split, save_json
from turath.features import FeatureExtractor, load_dev_features

REPEATS, ROUNDS, TAGS = 5, 3, ["DL-1", "DL-2", "DL-3"]


def median_time(fn):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def rounds_ms(models, ds, n):
    """ms per crop for each model: one value per round, after a warm-up."""
    for model in models.values():
        model.predict(ds, verbose=0)
    names, times = list(models), {k: [] for k in models}
    for r in range(ROUNDS):
        for k in names[r % len(names):] + names[:r % len(names)]:
            times[k].append(1000 * median_time(lambda: models[k].predict(ds, verbose=0)) / n)
    return times


def main():
    source = Path(sys.argv[1])
    cfg = load_config(REPO / "configs" / "config.yaml")
    out = cfg["paths"]["results_dir"]
    files = {t: source / f"P3R_mobilenetv2_{t}_seed42.keras" for t in TAGS}
    missing = [str(f) for f in files.values() if not f.is_file()]
    if missing:
        raise SystemExit("Saved models not found:\n" + "\n".join(missing))
    val = load_split(cfg, ("val",))
    paths, n = val["crop_path"].tolist(), len(val)
    size = tuple(cfg["data"]["image_size"])

    def load(p):
        return tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), size)
    ds = tf.data.Dataset.from_tensor_slices(paths).map(load).batch(cfg["deep"]["batch_size"])

    # 1. Corrected copy of DL-1. The original file is only read.
    original = tf.keras.models.load_model(files["DL-1"])
    corrected = tf.keras.models.load_model(files["DL-1"], compile=False)
    corrected.compile(optimizer=tf.keras.optimizers.Adam(cfg["deep"]["head_lr"]),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    (out / "models").mkdir(exist_ok=True)
    fixed_file = out / "models" / "DL-1_seed42_corrected.keras"
    corrected.save(fixed_file)
    corrected = tf.keras.models.load_model(fixed_file)            # time the file, not the object in memory
    a, b = original.predict(ds, verbose=0), corrected.predict(ds, verbose=0)
    same, gap = int((a.argmax(1) == b.argmax(1)).sum()), float(np.abs(a - b).max())
    weights_equal = all(np.array_equal(x, y) for x, y in zip(original.get_weights(), corrected.get_weights()))
    print(f"Weights identical: {weights_equal} | same class on {same}/{n} validation crops | largest probability difference {gap:.2e}")
    if not weights_equal or same != n:
        raise SystemExit("The corrected file does not agree with the original. Do not use its timing.")
    t = rounds_ms({"original file": original, "corrected file": corrected}, ds, n)
    check = pd.DataFrame([{"DL-1": k, "jit_compile": m.jit_compile, "ms_per_crop": min(t[k]),
                           "rounds_ms": [round(x, 2) for x in t[k]]}
                          for k, m in (("original file", original), ("corrected file", corrected))])
    check.to_csv(out / "dl1_correction.csv", index=False)
    print(check.round(2).to_string(index=False), flush=True)

    # 2. All 13 models on this CPU.
    fx, F = FeatureExtractor(cfg), load_dev_features(cfg)
    feature_ms = {f: 1000 * median_time(lambda f=f: fx.transform(paths[:200], f)) / 200 for f in cfg["classical"]["feature_sets"]}
    best = pd.read_csv(PUBLISHED / "cv_best_per_model.csv")
    held = pd.read_csv(PUBLISHED / "classical_holdout_val.csv").set_index("Model")["Validation Macro-F1"]
    rows = []
    for _, r in best[best["Model"] != "Dummy (Most Frequent)"].iterrows():
        X, name = F["sets"][r["Features"]], f"{r['Features']} + {r['Model']}"
        model = build_best(cfg, r).fit(X[F["is_train"]], F["y"][F["is_train"]])
        ms = 1000 * median_time(lambda: model.predict(X[F["is_val"]])) / n
        rows.append({"Model": name, "family": "classical", "val_macro_f1": held[name], "feature_ms_per_crop": feature_ms[r["Features"]],
                     "model_ms_per_crop": ms, "total_ms_per_crop": feature_ms[r["Features"]] + ms, "size_mb": len(pickle.dumps(model)) / 1e6})
    models = {"DL-1": corrected, **{k: tf.keras.models.load_model(files[k]) for k in TAGS[1:]}}
    t = rounds_ms(models, ds, n)
    runs = pd.read_csv(PUBLISHED / "dl_runs.csv")
    for k in TAGS:
        f = fixed_file if k == "DL-1" else files[k]
        rows.append({"Model": f"MobileNetV2 {k}" + (" (corrected file)" if k == "DL-1" else ""), "family": "deep",
                     "val_macro_f1": runs.loc[runs["Model"].str.startswith(k), "Validation Macro-F1"].mean(),
                     "feature_ms_per_crop": 0.0, "model_ms_per_crop": min(t[k]), "total_ms_per_crop": min(t[k]),
                     "rounds_ms": [round(x, 2) for x in t[k]], "size_mb": f.stat().st_size / 1e6})
    table = pd.DataFrame(rows)
    table.to_csv(out / "cpu_timing.csv", index=False)
    cpu = subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()
    save_json({"cpu": cpu, "cores": os.cpu_count(), "repeats": REPEATS, "rounds": ROUNDS, "batch": cfg["deep"]["batch_size"],
               "timed_on": f"{n} validation crops (features: first 200)", "tensorflow": tf.__version__,
               "python": platform.python_version()}, out / "cpu_hardware.json")
    print("\n" + cpu, "| cores:", os.cpu_count())
    print(table.drop(columns="rounds_ms").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
