"""Equal-budget tuning of five classical models with grouped CV (P3 Step 26B + 26C).

- Development data = train + val crops. The test split is never loaded.
- 5-fold StratifiedGroupKFold on visual_group; no group on both sides of a fold.
- Same number of random-search trials and the same folds for every model family.
- StandardScaler (and PCA for GB) live inside the pipeline, refitted per fold.
- class_weight="balanced" everywhere it is supported.
- Every model is tuned on HOG and on HOG+Colour+LBP (feature ablation).
    python -m turath.classical --config configs/config.yaml
Outputs (results/final/): cv_all_trials.csv, cv_best_per_model.csv,
classical_per_class_oof.csv, classical_holdout_val.csv
Tuning takes hours, so finished work is kept in <results folder>/classical_checkpoint/.
An interrupted run continues from there; a run with other settings refuses to use it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import (ParameterSampler, StratifiedGroupKFold,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .common import class_names, load_config, parse_args, set_seed
from .features import load_dev_features

warnings.filterwarnings("ignore", category=UserWarning)

SEARCH_SPACES = {
    "Logistic Regression": {"clf__C": loguniform(1e-4, 1e0)},
    "Linear SVM": {"clf__C": loguniform(1e-5, 1e-1)},
    "RBF-SVM": {"clf__C": loguniform(1e-1, 1e3), "clf__gamma": loguniform(1e-5, 1e-2)},
    "Random Forest": {"clf__n_estimators": randint(200, 600),
                      "clf__max_depth": [None, 20, 40],
                      "clf__max_features": ["sqrt", "log2", 0.05],
                      "clf__min_samples_leaf": randint(1, 4)},
    "Gradient Boosting": {"clf__learning_rate": loguniform(0.02, 0.2),
                          "clf__max_iter": randint(100, 300),
                          "clf__max_leaf_nodes": randint(15, 48),
                          "clf__l2_regularization": loguniform(1e-4, 1e0)},
}


def make_model(name: str, seed: int, pca_components: int = 128) -> Pipeline:
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    elif name == "Linear SVM":
        clf = LinearSVC(dual=False, max_iter=5000, class_weight="balanced", random_state=seed)
    elif name == "RBF-SVM":
        clf = SVC(kernel="rbf", class_weight="balanced", random_state=seed)
    elif name == "Random Forest":
        clf = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed)
    elif name == "Gradient Boosting":
        clf = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                             random_state=seed)
    else:
        raise ValueError(name)
    steps = [("scale", StandardScaler())]
    if name == "Gradient Boosting":
        steps.append(("pca", PCA(n_components=pca_components, random_state=seed)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def trial_params(name: str, n_trials: int, seed: int, trial: int) -> dict:
    return list(ParameterSampler(SEARCH_SPACES[name], n_iter=n_trials, random_state=seed))[trial]


def build_best(cfg: dict, row) -> Pipeline:
    c = cfg["classical"]
    seed = cfg["seeds"]["classical"]
    params = trial_params(row["Model"], c["n_trials"], seed, int(row["Trial"]))
    return make_model(row["Model"], seed, c["gb_pca_components"]).set_params(**params)


def save_csv(rows: list[dict], path) -> None:
    """Write to a temporary file first, so a disconnect never leaves a half-written CSV."""
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_csv(path) -> list[dict]:
    return pd.read_csv(path, float_precision="round_trip").to_dict("records") if path.exists() else []


def open_checkpoint(cfg: dict, F: dict):
    """Folder with the finished trials of this run; stops if they came from other settings."""
    folder = cfg["paths"]["results_dir"] / "classical_checkpoint"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256(json.dumps([cfg["classical"], cfg["seeds"]["classical"], cfg["features"]],
                                       sort_keys=True).encode())
    digest.update(cfg["paths"]["split_csv"].read_bytes())
    digest.update(F["sets"]["HOG+Colour+LBP"].tobytes())
    key = folder / "settings.sha256"
    if key.exists() and key.read_text() != digest.hexdigest():
        raise SystemExit(f"{folder} was written with other settings or features. "
                         "Delete that folder or choose a new results folder.")
    key.write_text(digest.hexdigest())
    return folder


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    c, seed, out = cfg["classical"], cfg["seeds"]["classical"], cfg["paths"]["results_dir"]
    set_seed(seed)
    F = load_dev_features(cfg)
    y, groups = F["y"], F["groups"]
    n_classes = cfg["data"]["num_classes"]

    cv = StratifiedGroupKFold(n_splits=c["n_folds"], shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(y)), y, groups))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te]), "visual group leaked across folds"
    print(f"{c['n_folds']} grouped folds; no group overlap.")

    ckpt = open_checkpoint(cfg, F)
    trials, t_all = load_csv(ckpt / "trials.csv"), time.time()
    done = {(r["Features"], r["Model"], int(r["Trial"])) for r in trials}
    if done:
        print(f"Continuing: {len(done)} finished trials found.")
    for feat in c["feature_sets"]:
        X = F["sets"][feat]
        for name in c["models"]:
            for t in range(c["n_trials"]):
                if (feat, name, t) in done:
                    continue
                params = trial_params(name, c["n_trials"], seed, t)
                model = make_model(name, seed, c["gb_pca_components"]).set_params(**params)
                t0 = time.time()
                s = cross_validate(model, X, y, cv=folds,
                                   scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
                                   n_jobs=1 if name == "Random Forest" else -1)
                trials.append({
                    "Features": feat, "Model": name, "Trial": t,
                    "Params": json.dumps({k.replace("clf__", ""): (float(v) if isinstance(v, float) else v)
                                          for k, v in params.items()}, default=str),
                    "CV Macro-F1 mean": s["test_macro_f1"].mean(),
                    "CV Macro-F1 std": s["test_macro_f1"].std(ddof=1),
                    "CV Accuracy mean": s["test_accuracy"].mean(),
                    "CV Accuracy std": s["test_accuracy"].std(ddof=1),
                    "Fold Macro-F1": json.dumps([round(float(v), 6) for v in s["test_macro_f1"]]),
                    "Seconds": time.time() - t0,
                })
                save_csv(trials, ckpt / "trials.csv")
                r = trials[-1]
                print(f"[{feat:>14} | {name:<19} | trial {t}] "
                      f"{r['CV Macro-F1 mean']:.4f} ± {r['CV Macro-F1 std']:.4f} ({r['Seconds']:.0f}s)", flush=True)
    trials_df = pd.DataFrame(trials)
    trials_df.to_csv(out / "cv_all_trials.csv", index=False)

    dummy = cross_validate(DummyClassifier(strategy="most_frequent"), F["sets"]["HOG"], y, cv=folds,
                           scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"})
    best = (trials_df.sort_values("CV Macro-F1 mean", ascending=False)
            .groupby(["Features", "Model"], as_index=False).first()
            .sort_values("CV Macro-F1 mean", ascending=False))
    best = pd.concat([best, pd.DataFrame([{
        "Features": "-", "Model": "Dummy (Most Frequent)", "Trial": 0, "Params": "{}",
        "CV Macro-F1 mean": dummy["test_macro_f1"].mean(),
        "CV Macro-F1 std": dummy["test_macro_f1"].std(ddof=1),
        "CV Accuracy mean": dummy["test_accuracy"].mean(),
        "CV Accuracy std": dummy["test_accuracy"].std(ddof=1),
        "Fold Macro-F1": json.dumps([round(float(v), 6) for v in dummy["test_macro_f1"]]),
        "Seconds": 0.0}])], ignore_index=True)
    best.to_csv(out / "cv_best_per_model.csv", index=False)
    print(f"Tuning time in this session: {(time.time() - t_all) / 60:.1f} min; "
          f"all trials: {trials_df['Seconds'].sum() / 60:.1f} min")

    # Per-class P/R from out-of-fold predictions, and train -> val hold-out scores
    names = class_names(cfg)
    per_class, holdout = load_csv(ckpt / "per_class.csv"), load_csv(ckpt / "holdout.csv")
    finished = {r["Model"] for r in holdout}
    per_class = [r for r in per_class if r["Model"] in finished]
    for _, row in best[best["Model"] != "Dummy (Most Frequent)"].iterrows():
        X = F["sets"][row["Features"]]
        label = f"{row['Features']} + {row['Model']}"
        if label in finished:
            continue
        oof = cross_val_predict(build_best(cfg, row), X, y, cv=folds)
        p, r, f, s = precision_recall_fscore_support(y, oof, labels=np.arange(n_classes), zero_division=0)
        per_class += [{"Model": label, "class_id": k, "class_name": names[k], "precision": p[k],
                       "recall": r[k], "f1": f[k], "support": s[k]} for k in range(n_classes)]
        m = build_best(cfg, row).fit(X[F["is_train"]], y[F["is_train"]])
        pred = m.predict(X[F["is_val"]])
        holdout.append({"Model": label, "Features": row["Features"], "Family": row["Model"],
                        "Validation Accuracy": accuracy_score(y[F["is_val"]], pred),
                        "Validation Macro-F1": f1_score(y[F["is_val"]], pred, average="macro",
                                                        labels=np.arange(n_classes), zero_division=0)})
        save_csv(per_class, ckpt / "per_class.csv")
        save_csv(holdout, ckpt / "holdout.csv")      # last: it marks this model as finished
        print(f"Per-class and hold-out scores saved: {label}", flush=True)
    pd.DataFrame(per_class).to_csv(out / "classical_per_class_oof.csv", index=False)
    pd.DataFrame(holdout).to_csv(out / "classical_holdout_val.csv", index=False)
    print(best[["Features", "Model", "CV Macro-F1 mean", "CV Macro-F1 std"]].to_string(index=False))
    print("Test split not used.")


if __name__ == "__main__":
    main()
