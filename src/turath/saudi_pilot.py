"""Small Saudi motif pilot (Sadu + Al-Qatt Al-Asiri). Preliminary evidence only.

Input (from the Saudi collection notebook, step S8), under saudi.dataset_root:
  images/*.jpg, labels/*.txt (YOLO), classes_name.yaml, source_groups.csv (file, group_id)
Protocol, fixed BEFORE looking at Saudi results:
  - crops from every valid box, at most max_per_class per class (seed 42)
  - classes with < min_crops or < min_groups are dropped and listed
  - StratifiedGroupKFold (n_folds) on group_id: one wall / textile never sits in two folds
  - no tuning on Saudi data: the classical model reuses the configuration selected on
    CHINTEXDB-PERU28 (cv_best_per_model.csv) plus HOG+Logistic Regression as the simple
    baseline; MobileNetV2 uses the PERU28 settings (DL-1 frozen, DL-3 fine-tuned + aug)
  - early stopping uses a group hold-out inside each training fold, never the scoring fold
  - report mean ± std over folds, per-class P/R, pooled confusion matrix
    python -m turath.saudi_pilot --config configs/config.yaml          (all models)
    python -m turath.saudi_pilot --config configs/config.yaml --no-deep (CPU only)
Outputs (results/saudi_pilot/): pilot_mode.json, dataset_summary.csv, dropped_classes.csv,
feasibility_nn.csv, embedding_pca.png, peru28_lookup.csv (optional), transfer_comparison.csv
(exploratory transfer check: HOG / ImageNet MobileNetV2 / PERU28-fine-tuned MobileNetV2 features), and, in motif/craft mode,
crops.csv, fold_results.csv, pilot_results.csv, per_class.csv, confusion_<model>.csv
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .classical import build_best, make_model
from .common import REPO, load_config, set_seed
from .make_crops import box_from_line


def read_classes(path: Path) -> dict[int, str]:
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = meta["names"] if isinstance(meta, dict) and "names" in meta else meta
    return {i: str(n) for i, n in enumerate(names)} if isinstance(names, list) else \
        {int(k): str(v) for k, v in names.items()}


def build_crops(cfg: dict, s: dict, out: Path) -> tuple[pd.DataFrame, dict[int, str]]:
    root = s["root"]
    classes = read_classes(root / "classes_name.yaml")
    groups = pd.read_csv(root / "source_groups.csv").set_index("file")["group_id"].astype(str)
    size = tuple(cfg["data"]["image_size"])
    cand = []
    for img in sorted((root / "images").glob("*.jpg")):
        lab = root / "labels" / f"{img.stem}.txt"
        if not lab.is_file():
            continue
        for no, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                cid = int(line.split()[0]); box = box_from_line(line)
            except (ValueError, IndexError):
                continue
            if cid in classes and all(math.isfinite(v) for v in box) and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
                cand.append((cid, img, no, box))
    rng = np.random.default_rng(cfg["seeds"]["split"])
    chosen = []
    for cid in sorted(classes):
        items = [c for c in cand if c[0] == cid]
        k = min(s["max_per_class"], len(items))
        chosen += [items[int(i)] for i in rng.choice(len(items), size=k, replace=False)] if k else []
    rows, crop_dir = [], out / "crops"
    for cid, img, no, (x1, y1, x2, y2) in chosen:
        with Image.open(img) as im:
            im = im.convert("RGB"); w, h = im.size
            crop = im.crop((max(0, int(x1 * w)), max(0, int(y1 * h)), min(w, math.ceil(x2 * w)), min(h, math.ceil(y2 * h))))
            p = crop_dir / f"class_{cid:02d}" / f"{img.stem}_box_{no:04d}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            crop.resize(size, Image.Resampling.BILINEAR).save(p, quality=85)
        rows.append({"crop_path": str(p), "source_image": img.name, "class_id": cid,
                     "class_name": classes[cid], "annotation_line": no,
                     "group_id": groups.get(img.name, f"img_{img.name}")})
    return pd.DataFrame(rows), classes


def deep_fold(cfg, train_df, test_df, n_classes, fine_tune, seed, inner_frac):
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight
    from .deep import build_model, fit, make_dataset, unfreeze_top
    d, size = cfg["deep"], tuple(cfg["data"]["image_size"])
    tr_idx = es_idx = None
    want = set(np.unique(train_df["y"]))
    for k in range(50):  # group hold-out for early stopping that leaves every class in training
        gss = GroupShuffleSplit(n_splits=1, test_size=inner_frac, random_state=seed + k)
        a, b = next(gss.split(train_df, groups=train_df["group_id"]))
        if set(np.unique(train_df["y"].iloc[a])) == want:
            tr_idx, es_idx = a, b
            break
    if tr_idx is None:  # e.g. a class with a single training group: hold out by crop instead and say so
        print("WARNING: no group hold-out keeps every class; early stopping uses a crop-level hold-out in this fold")
        rs = np.random.RandomState(seed); perm = rs.permutation(len(train_df)); cut = max(1, int(len(perm) * inner_frac))
        es_idx, tr_idx = perm[:cut], perm[cut:]
    tr, es = train_df.iloc[tr_idx], train_df.iloc[es_idx]
    present = np.unique(tr["y"])
    w = compute_class_weight("balanced", classes=present, y=tr["y"])
    cw = {int(c): float(v) for c, v in zip(present, w)}
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    cfg_local = {**cfg, "data": {**cfg["data"], "num_classes": n_classes}}
    model, backbone = build_model(cfg_local, augment=fine_tune, seed=seed)
    tr_ds = make_dataset(tr, tr["y"].to_numpy(), size, d["batch_size"], True, seed)
    es_ds = make_dataset(es, es["y"].to_numpy(), size, d["batch_size"], False, seed)
    fit(model, tr_ds, es_ds, d["head_lr"], d["head_epochs"], d["patience"], cw)
    if fine_tune:
        unfreeze_top(backbone, d["unfreeze_from"])
        fit(model, tr_ds, es_ds, d["fine_tune_lr"], d["fine_tune_epochs"], d["patience"], cw)
    te_ds = make_dataset(test_df, test_df["y"].to_numpy(), size, d["batch_size"], False, seed)
    return model.predict(te_ds, verbose=0).argmax(axis=1)


def craft_of(name: str) -> str:
    n = name.lower()
    return "Al-Qatt" if n.startswith("qatt") else ("Sadu" if n.startswith("sadu") else name)


def embed(cfg, crops, use_deep):
    """Feature vectors for every crop: MobileNetV2 ImageNet GAP features, or handcrafted."""
    if use_deep:
        import tensorflow as tf
        from .deep import make_dataset
        size = tuple(cfg["data"]["image_size"])
        base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False,
                                                 input_shape=size + (3,), pooling="avg")
        inp = tf.keras.Input(shape=size + (3,))
        model = tf.keras.Model(inp, base(tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0)(inp), training=False))
        ds = make_dataset(crops, np.zeros(len(crops), int), size, 32, False, 42)
        return model.predict(ds, verbose=0), "MobileNetV2 (ImageNet, frozen)"
    from .features import FeatureExtractor
    return FeatureExtractor(cfg).transform(crops["crop_path"], "HOG+Colour+LBP"), "HOG+Colour+LBP"


def feasibility(cfg, crops, out, use_deep, peru_model):
    X, space = embed(cfg, crops, use_deep)
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8
    sim = Xn @ Xn.T
    g = crops["group_id"].to_numpy()
    sim[g[:, None] == g[None, :]] = -np.inf          # neighbour must come from another wall / textile
    has = np.isfinite(sim).any(1)
    nn = sim.argmax(1)
    cls, craft = crops["class_name"].to_numpy(), crops["craft"].to_numpy()
    rows = []
    for name in sorted(set(cls)):
        m = (cls == name) & has
        other = [(cls[g != gi] == name).mean() for gi in g[m]] if m.any() else []
        rows.append({"class_name": name, "craft": craft_of(name), "crops": int((cls == name).sum()),
                     "groups": int(crops.loc[cls == name, "group_id"].nunique()),
                     "nn_same_class": float((cls[nn[m]] == name).mean()) if m.any() else np.nan,
                     "chance_same_class": float(np.mean(other)) if len(other) else np.nan,
                     "nn_same_craft": float((craft[nn[m]] == craft_of(name)).mean()) if m.any() else np.nan})
    tot = {"class_name": "ALL", "craft": "-", "crops": len(crops), "groups": int(crops["group_id"].nunique()),
           "nn_same_class": float((cls[nn[has]] == cls[has]).mean()) if has.any() else np.nan,
           "chance_same_class": np.nan,
           "nn_same_craft": float((craft[nn[has]] == craft[has]).mean()) if has.any() else np.nan}
    fe = pd.DataFrame(rows + [tot]); fe["feature_space"] = space
    fe.to_csv(out / "feasibility_nn.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    Z = PCA(n_components=2, random_state=0).fit_transform(Xn)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    marks = {"Sadu": "o", "Al-Qatt": "^"}
    for name in sorted(set(cls)):
        m = cls == name
        ax.scatter(Z[m, 0], Z[m, 1], s=18, alpha=.75, marker=marks.get(craft_of(name), "s"), label=f"{name} ({m.sum()})")
    ax.set_title(f"Saudi motif crops in {space} feature space (PCA)", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "embedding_pca.png", dpi=160); plt.close(fig)

    if use_deep and peru_model is not None and Path(peru_model).exists():
        import tensorflow as tf
        from .common import class_names
        from .deep import make_dataset
        m = tf.keras.models.load_model(peru_model)
        ds = make_dataset(crops, np.zeros(len(crops), int), tuple(cfg["data"]["image_size"]), 32, False, 42)
        pred = m.predict(ds, verbose=0).argmax(1)
        peru = class_names(cfg)
        look = (pd.DataFrame({"class_name": cls, "peru28_motif": [peru[i] for i in pred]})
                .groupby(["class_name", "peru28_motif"]).size().rename("crops").reset_index()
                .sort_values(["class_name", "crops"], ascending=[True, False]).groupby("class_name").head(3))
        look.to_csv(out / "peru28_lookup.csv", index=False)
    print(fe.to_string(index=False))
    return fe


def peru28_features(cfg, crops, model_path):
    """GAP features from a MobileNetV2 trained on CHINTEXDB-PERU28 (its 28-class head is dropped)."""
    import tensorflow as tf
    from .deep import make_dataset
    m = tf.keras.models.load_model(model_path, compile=False)
    gap = [l for l in m.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)][-1]
    fx = tf.keras.Model(m.inputs, gap.output)
    ds = make_dataset(crops, np.zeros(len(crops), int), tuple(cfg["data"]["image_size"]), 32, False, 42)
    return fx.predict(ds, verbose=0)


def nn_rates(X, crops):
    """Cross-group 1-NN agreement (motif, craft) and the matching chance rates."""
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8
    sim = Xn @ Xn.T
    g = crops["group_id"].to_numpy()
    same_g = g[:, None] == g[None, :]
    sim[same_g] = -np.inf
    has = np.isfinite(sim).any(1)
    nn = sim.argmax(1)
    cls, craft = crops["class_name"].to_numpy(), crops["craft"].to_numpy()
    other = ~same_g
    ch_cls = [(cls[other[i]] == cls[i]).mean() for i in np.where(has)[0]]
    ch_craft = [(craft[other[i]] == craft[i]).mean() for i in np.where(has)[0]]
    return {"NN same motif": float((cls[nn[has]] == cls[has]).mean()), "Chance motif": float(np.mean(ch_cls)),
            "NN same craft": float((craft[nn[has]] == craft[has]).mean()), "Chance craft": float(np.mean(ch_craft))}


def transfer(cfg, s, crops, out, use_deep, transfer_model, mode, sub, seed):
    """Exploratory transfer check: does PERU28 textile-motif training give better features for Saudi motifs?
    Same crops, same groups, same folds; only the frozen feature extractor changes. No tuning (fixed C=1)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from .features import FeatureExtractor
    spaces = [("HOG+Colour+LBP (no transfer)", lambda: FeatureExtractor(cfg).transform(crops["crop_path"], "HOG+Colour+LBP"))]
    if use_deep:
        spaces.append(("MobileNetV2, ImageNet only (A)", lambda: embed(cfg, crops, True)[0]))
        if transfer_model is not None and Path(transfer_model).exists():
            spaces.append(("MobileNetV2, ImageNet + PERU28 fine-tuned (B)", lambda: peru28_features(cfg, crops, transfer_model)))
        else:
            print(f"Transfer model not found ({transfer_model}); row B is skipped.")
    folds = None
    if mode != "descriptive":
        pos = {p: i for i, p in enumerate(crops["crop_path"])}
        idx = sub["crop_path"].map(pos).to_numpy()
        cv = StratifiedGroupKFold(n_splits=s["n_folds"], shuffle=True, random_state=seed)
        folds = list(cv.split(np.zeros(len(sub)), sub["y"], sub["group_id"]))
    rows = []
    for name, get in spaces:
        X = np.asarray(get(), dtype="float32")
        r = {"Feature extractor": name, "Dims": X.shape[1], **nn_rates(X, crops), "Mode": mode}
        if folds is not None:
            Xs, y, f1s = X[idx], sub["y"].to_numpy(), []
            for tr, te in folds:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
                clf.fit(Xs[tr], y[tr])
                f1s.append(f1_score(y[te], clf.predict(Xs[te]), average="macro", labels=np.unique(y), zero_division=0))
            r.update({"Head": "Logistic regression (C=1, balanced)", "Macro-F1 mean": float(np.mean(f1s)),
                      "Macro-F1 std": float(np.std(f1s, ddof=1)), "Folds": len(folds)})
        rows.append(r)
    tc = pd.DataFrame(rows); tc.to_csv(out / "transfer_comparison.csv", index=False)
    print(tc.to_string(index=False))
    return tc


def classify(cfg, s, crops, names, out, use_deep, seed):
    n = len(names)
    cv = StratifiedGroupKFold(n_splits=s["n_folds"], shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(crops)), crops["y"], crops["group_id"]))
    for tr, te in folds:
        assert not set(crops["group_id"].iloc[tr]) & set(crops["group_id"].iloc[te])
    for k, (_, te) in enumerate(folds):
        if crops["y"].iloc[te].nunique() < n:
            print(f"WARNING: fold {k + 1} has only {crops['y'].iloc[te].nunique()} of {n} classes "
                  "(too few groups); its macro-F1 is capped. Use the pooled out-of-fold score (per_class.csv).")
    fold_of = np.empty(len(crops), int)
    for k, (_, te) in enumerate(folds):
        fold_of[te] = k
    crops.assign(fold=fold_of).to_csv(out / "crops.csv", index=False)

    from .features import FeatureExtractor
    fx = FeatureExtractor(cfg)
    feats = {fs: fx.transform(crops["crop_path"], fs) for fs in cfg["classical"]["feature_sets"]}
    peru_best = pd.read_csv(cfg["paths"]["results_dir"] / "cv_best_per_model.csv")
    top = peru_best[peru_best["Model"] != "Dummy (Most Frequent)"].iloc[0]
    models = {"Dummy (Most Frequent)": ("HOG", lambda: DummyClassifier(strategy="most_frequent")),
              "HOG + Logistic Regression (C=0.01)": ("HOG", lambda: make_model("Logistic Regression", seed).set_params(clf__C=0.01)),
              f"{top['Features']} + {top['Model']} (PERU28 config)": (top["Features"], lambda: build_best(cfg, top))}
    y = crops["y"].to_numpy()
    preds = {m: np.full(len(y), -1) for m in models}
    fold_rows = []
    for k, (tr, te) in enumerate(folds):
        for m, (fs, make) in models.items():
            t0 = time.time()
            p = make().fit(feats[fs][tr], y[tr]).predict(feats[fs][te]); preds[m][te] = p
            fold_rows.append({"Model": m, "Fold": k, "Macro-F1": f1_score(y[te], p, average="macro", labels=np.arange(n), zero_division=0),
                              "Accuracy": accuracy_score(y[te], p), "Seconds": time.time() - t0})
        if use_deep:
            for m, ft in [("MobileNetV2 DL-1 frozen", False), ("MobileNetV2 DL-3 fine-tuned + aug", True)]:
                t0 = time.time()
                p = deep_fold(cfg, crops.iloc[tr], crops.iloc[te], n, ft, cfg["seeds"]["deep"][0], s["inner_val_fraction"])
                preds.setdefault(m, np.full(len(y), -1))[te] = p
                fold_rows.append({"Model": m, "Fold": k, "Macro-F1": f1_score(y[te], p, average="macro", labels=np.arange(n), zero_division=0),
                                  "Accuracy": accuracy_score(y[te], p), "Seconds": time.time() - t0})
        print(f"fold {k} done")
    fr = pd.DataFrame(fold_rows); fr.to_csv(out / "fold_results.csv", index=False)
    summ = fr.groupby("Model").agg(**{"Macro-F1 mean": ("Macro-F1", "mean"), "Macro-F1 std": ("Macro-F1", "std"),
                                      "Accuracy mean": ("Accuracy", "mean"), "Accuracy std": ("Accuracy", "std")}).reset_index()
    summ["Folds"] = s["n_folds"]; summ["Crops"] = len(crops); summ["Classes"] = n
    summ.sort_values("Macro-F1 mean", ascending=False).to_csv(out / "pilot_results.csv", index=False)
    pc = []
    for m, p in preds.items():
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=np.arange(n), zero_division=0)
        pc += [{"Model": m, "class_name": names[i], "precision": pr[i], "recall": rc[i], "f1": f1[i], "support": sup[i]} for i in range(n)]
        safe = "".join(ch if ch.isalnum() else "_" for ch in m)
        pd.DataFrame(confusion_matrix(y, p, labels=np.arange(n)), index=names, columns=names).to_csv(out / f"confusion_{safe}.csv")
    pd.DataFrame(pc).to_csv(out / "per_class.csv", index=False)
    print(summ.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO / "configs" / "config.yaml"))
    ap.add_argument("--no-deep", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = dict(cfg["saudi"])
    s["root"] = Path(s["dataset_root"]) if Path(s["dataset_root"]).is_absolute() else REPO / s["dataset_root"]
    out = Path(s["results_dir"]) if Path(s["results_dir"]).is_absolute() else REPO / s["results_dir"]
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seeds"]["classical"]; set_seed(seed)
    use_deep = not args.no_deep
    peru_model = s.get("peru28_model")
    if peru_model and not Path(peru_model).is_absolute():
        peru_model = REPO / peru_model

    crops, classes = build_crops(cfg, s, out)
    assert len(crops), "No valid motif boxes found. Check images/ and labels/."
    crops["craft"] = crops["class_name"].map(craft_of)
    stats = crops.groupby(["class_id", "class_name"]).agg(crops=("crop_path", "size"),
                                                          photos=("source_image", "nunique"),
                                                          groups=("group_id", "nunique")).reset_index()
    stats["craft"] = stats["class_name"].map(craft_of)
    ok = (stats["crops"] >= s["min_crops_per_class"]) & (stats["groups"] >= s["min_groups_per_class"])
    stats.assign(kept=ok).to_csv(out / "dataset_summary.csv", index=False)
    stats[~ok].to_csv(out / "dropped_classes.csv", index=False)
    print(stats.to_string(index=False))

    feasibility(cfg, crops, out, use_deep, peru_model)

    crafts = crops.groupby("craft").agg(crops=("crop_path", "size"), groups=("group_id", "nunique"))
    mode_info = {"photos": int(crops["source_image"].nunique()), "crops": int(len(crops)),
                 "groups": int(crops["group_id"].nunique()), "classes_labelled": int(len(stats)),
                 "classes_passing": int(ok.sum()), "crafts": crafts.reset_index().to_dict(orient="records"),
                 "thresholds": {"min_crops": s["min_crops_per_class"], "min_groups": s["min_groups_per_class"],
                                "n_folds": s["n_folds"]}}
    if ok.sum() >= 2:
        mode = "motif"
        kept = sorted(stats.loc[ok, "class_id"])
        sub = crops[crops["class_id"].isin(kept)].reset_index(drop=True)
        sub["y"] = sub["class_id"].map({c: i for i, c in enumerate(kept)})
        names = [classes[c] for c in kept]
    elif len(crafts) >= 2 and (crafts["crops"] >= s["min_crops_per_class"]).all() and (crafts["groups"] >= s["n_folds"]).all():
        mode = "craft"
        names = sorted(crafts.index)
        sub = crops.copy(); sub["y"] = sub["craft"].map({c: i for i, c in enumerate(names)})
    else:
        mode = "descriptive"
    mode_info["mode"] = mode
    mode_info["reason"] = {"motif": f"{int(ok.sum())} motif classes pass the minimums",
                           "craft": "fewer than 2 motif classes pass; Sadu vs Al-Qatt is classified instead",
                           "descriptive": "too few photos / walls / textiles for any cross-validated classifier; "
                                          "only the feasibility analysis is reported"}[mode]
    from .common import save_json
    save_json(mode_info, out / "pilot_mode.json")
    print(f"Pilot mode: {mode} ({mode_info['reason']})")
    tm = s.get("transfer_model")
    if tm and not Path(tm).is_absolute():
        tm = REPO / tm
    transfer(cfg, s, crops, out, use_deep, tm, mode, sub if mode != "descriptive" else None, seed)
    if mode != "descriptive":
        classify(cfg, s, sub, names, out, use_deep, seed)


if __name__ == "__main__":
    main()
