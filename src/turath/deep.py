"""MobileNetV2 ladder on the same split, one factor at a time (P3 Step 26D).

  DL-1  frozen backbone, no augmentation
  DL-2  frozen backbone + augmentation           (adds augmentation)
  DL-3  DL-2 + top layers fine-tuned             (adds fine-tuning)
Seeds from configs/config.yaml (42, 123, 2026). Use a GPU (Colab T4).
The test split is not loaded.
    python -m turath.deep --config configs/config.yaml
Outputs: dl_runs.csv, dl_per_class_val.csv, dl_config.json, models/DL-*_seed42.keras
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

from .common import class_names, load_config, load_split, parse_args, save_json

CONFIGS = {
    "DL-1 Frozen, no augmentation": dict(augment=False, fine_tune=False),
    "DL-2 Frozen + augmentation": dict(augment=True, fine_tune=False),
    "DL-3 Fine-tuned top layers + augmentation": dict(augment=True, fine_tune=True),
}


def short(config_name: str) -> str:
    return config_name[:4]


def make_dataset(frame, labels, size, batch, shuffle, seed):
    def load(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.image.resize(image, size), label
    ds = tf.data.Dataset.from_tensor_slices((frame["crop_path"].astype(str).tolist(), labels))
    if shuffle:
        ds = ds.shuffle(len(frame), seed=seed, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model(cfg, augment, seed):
    d, size = cfg["deep"], tuple(cfg["data"]["image_size"])
    backbone = tf.keras.applications.MobileNetV2(weights=d["weights"], include_top=False,
                                                 input_shape=size + (3,))
    backbone.trainable = False
    inputs = tf.keras.Input(shape=size + (3,))
    x = inputs
    if augment:
        a = d["augmentation"]
        x = tf.keras.Sequential([
            tf.keras.layers.RandomFlip(a["flip"], seed=seed),
            tf.keras.layers.RandomRotation(a["rotation_factor"], fill_mode="reflect", seed=seed),
            tf.keras.layers.RandomZoom((-a["zoom_in"], 0.0), fill_mode="reflect", seed=seed),
        ], name="augmentation")(x)          # active only when training=True
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0)(x)   # = mobilenet_v2.preprocess_input
    x = backbone(x, training=False)                             # BatchNorm stays in inference mode
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(d["dropout"], seed=seed)(x)
    outputs = tf.keras.layers.Dense(cfg["data"]["num_classes"], activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), backbone


def unfreeze_top(backbone, first_layer):
    backbone.trainable = True
    reached = False
    for layer in backbone.layers:
        reached = reached or layer.name == first_layer
        layer.trainable = reached and not isinstance(layer, tf.keras.layers.BatchNormalization)
    return sum(layer.trainable for layer in backbone.layers)


def fit(model, train_ds, val_ds, lr, epochs, patience, class_weight):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                     verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=patience, restore_best_weights=True)])
    return len(hist.history["loss"])


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    d, out = cfg["deep"], cfg["paths"]["results_dir"]
    (out / "models").mkdir(exist_ok=True)
    size, n = tuple(cfg["data"]["image_size"]), cfg["data"]["num_classes"]
    names = class_names(cfg)
    dev = load_split(cfg, ("train", "val"))
    train_df, val_df = dev[dev["split"] == "train"], dev[dev["split"] == "val"]
    y_train, y_val = train_df["class_id"].to_numpy(int), val_df["class_id"].to_numpy(int)
    w = compute_class_weight("balanced", classes=np.arange(n), y=y_train)
    class_weight = {i: float(v) for i, v in enumerate(w)}
    print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

    rows, per_class = [], []
    for config_name, c in CONFIGS.items():
        for seed in cfg["seeds"]["deep"]:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            t0 = time.time()
            train_ds = make_dataset(train_df, y_train, size, d["batch_size"], True, seed)
            val_ds = make_dataset(val_df, y_val, size, d["batch_size"], False, seed)
            model, backbone = build_model(cfg, c["augment"], seed)
            ep_head = fit(model, train_ds, val_ds, d["head_lr"], d["head_epochs"], d["patience"], class_weight)
            ep_ft, n_unfrozen = 0, 0
            if c["fine_tune"]:
                n_unfrozen = unfreeze_top(backbone, d["unfreeze_from"])
                ep_ft = fit(model, train_ds, val_ds, d["fine_tune_lr"], d["fine_tune_epochs"],
                            d["patience"], class_weight)
            train_s = time.time() - t0
            pred = model.predict(val_ds, verbose=0).argmax(axis=1)
            mf1 = f1_score(y_val, pred, average="macro", labels=np.arange(n), zero_division=0)
            rows.append({"Model": config_name, "Seed": seed,
                         "Validation Accuracy": accuracy_score(y_val, pred),
                         "Validation Macro-F1": mf1, "Head epochs": ep_head,
                         "Fine-tune epochs": ep_ft, "Unfrozen backbone layers": n_unfrozen,
                         "Training seconds": train_s})
            p, r, f, s = precision_recall_fscore_support(y_val, pred, labels=np.arange(n), zero_division=0)
            per_class += [{"Model": config_name, "Seed": seed, "class_id": k, "class_name": names[k],
                           "precision": p[k], "recall": r[k], "f1": f[k], "support": s[k]} for k in range(n)]
            print(f"{config_name} | seed {seed}: macro-F1 {mf1:.4f} ({train_s / 60:.1f} min)")
            if seed == cfg["seeds"]["deep"][0]:
                model.save(out / "models" / f"{short(config_name)}_seed{seed}.keras")

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "dl_runs.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "dl_per_class_val.csv", index=False)
    save_json({**d, "image_size": list(size), "seeds": cfg["seeds"]["deep"],
               "class_weight": "balanced", "tensorflow_version": tf.__version__,
               "test_evaluated": False}, out / "dl_config.json")
    print(runs.groupby("Model")["Validation Macro-F1"].agg(["mean", "std"]).to_string())
    print("Test split not used.")


if __name__ == "__main__":
    main()
