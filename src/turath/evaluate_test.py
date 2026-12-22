"""Freeze protocol v2, then evaluate on the held-out test split ONCE (P3 Step 26F).

Selection uses validation evidence only:
  best classical = highest grouped-CV macro-F1 (cv_best_per_model.csv)
  best deep      = highest mean validation macro-F1 over seeds (dl_runs.csv)
A guard refuses to run twice in the same results folder. Note for the paper: this test split was used once
before (P3 Step 23B, frozen MobileNetV2), so it is not pristine.
    python -m turath.evaluate_test --config configs/config.yaml
Outputs: protocol_v2.json, test_results.csv, test_predictions.csv, test_report_*.csv
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .classical import build_best
from .common import class_names, load_config, load_split, parse_args, save_json
from .deep import make_dataset, short
from .features import FeatureExtractor, load_dev_features


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    out, n = cfg["paths"]["results_dir"], cfg["data"]["num_classes"]
    guard = out / "test_results.csv"
    if guard.exists():
        raise SystemExit(f"{guard} already exists, so the test split is not evaluated again. "
                         "To reproduce the study, run scripts/run_all.sh: it writes to a separate folder.")

    best = pd.read_csv(out / "cv_best_per_model.csv")
    best_cls = best[best["Model"] != "Dummy (Most Frequent)"].iloc[0]
    runs = pd.read_csv(out / "dl_runs.csv")
    dl_mean = runs.groupby("Model")["Validation Macro-F1"].mean()
    best_dl = dl_mean.idxmax()
    seed0 = cfg["seeds"]["deep"][0]
    protocol = {
        "protocol_version": "final_v2",
        "split_sha256": hashlib.sha256(cfg["paths"]["split_csv"].read_bytes()).hexdigest(),
        "classical_model": f"{best_cls['Features']} + {best_cls['Model']}",
        "classical_params": best_cls["Params"],
        "classical_cv_macro_f1": float(best_cls["CV Macro-F1 mean"]),
        "classical_refit_on": "train + val",
        "deep_model": best_dl, "deep_val_macro_f1_mean": float(dl_mean.max()),
        "deep_model_file": f"models/{short(best_dl)}_seed{seed0}.keras",
        "selection_metric": "macro-F1 on grouped CV / validation",
        "test_previously_used": "once, P3 Step 23B (frozen MobileNetV2, protocol v1)",
    }
    save_json(protocol, out / "protocol_v2.json")

    import tensorflow as tf  # imported late so the classical part runs without TF
    F = load_dev_features(cfg)
    test_df = load_split(cfg, ("test",))
    y_test = test_df["class_id"].to_numpy(int)
    fx = FeatureExtractor(cfg)
    cls_model = build_best(cfg, best_cls).fit(F["sets"][best_cls["Features"]], F["y"])
    cls_pred = cls_model.predict(fx.transform(test_df["crop_path"], best_cls["Features"]))
    model = tf.keras.models.load_model(out / protocol["deep_model_file"])
    ds = make_dataset(test_df, y_test, tuple(cfg["data"]["image_size"]), cfg["deep"]["batch_size"], False, seed0)
    dl_pred = model.predict(ds, verbose=0).argmax(axis=1)

    names = class_names(cfg)
    rows = []
    for label, pred in [(protocol["classical_model"], cls_pred), ("MobileNetV2 " + best_dl, dl_pred)]:
        rows.append({"Model": label, "Test Accuracy": accuracy_score(y_test, pred),
                     "Test Macro-F1": f1_score(y_test, pred, average="macro",
                                               labels=np.arange(n), zero_division=0)})
        rep = classification_report(y_test, pred, labels=np.arange(n), target_names=names,
                                    zero_division=0, output_dict=True)
        safe = "".join(ch if ch.isalnum() else "_" for ch in label)
        pd.DataFrame(rep).T.to_csv(out / f"test_report_{safe}.csv")
    rows.append({"Model": "Reference v1: MobileNetV2 frozen (P3 Step 23B)",
                 "Test Accuracy": 0.6361746361746362, "Test Macro-F1": 0.6378335614114112})
    test_df.assign(classical_pred=cls_pred, deep_pred=dl_pred).to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(guard, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
