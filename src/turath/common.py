"""Config, paths, split loading and seeding shared by every step."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(REPO / "configs" / "config.yaml"))
    return parser.parse_args()


def load_config(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else REPO / p
    cfg["paths"]["results_dir"].mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_split(cfg: dict, splits=("train", "val")) -> pd.DataFrame:
    """Saved leakage-aware split. The test split is only returned when asked for."""
    df = pd.read_csv(cfg["paths"]["split_csv"])
    expected = cfg["data"]["expected_counts"]
    for name, n in expected.items():
        got = int((df["split"] == name).sum())
        assert got == n, f"{name}: expected {n} crops, found {got}"
    df = df[df["split"].isin(splits)].reset_index(drop=True)
    df["crop_path"] = [str(cfg["paths"]["crops_dir"] / f) for f in df["crop_file"]]
    return df


def class_names(cfg: dict) -> list[str]:
    df = pd.read_csv(cfg["paths"]["split_csv"])
    names = df.drop_duplicates("class_id").set_index("class_id")["class_name"]
    return [names[i] for i in range(cfg["data"]["num_classes"])]


def save_json(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
