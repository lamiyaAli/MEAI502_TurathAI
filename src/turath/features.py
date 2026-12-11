"""Handcrafted features: HOG, HSV colour histograms + moments, multi-scale LBP.

Each feature is computed from one crop only, so nothing is fitted across images.
    python -m turath.features --config configs/config.yaml   (train + val only)
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog, local_binary_pattern

from .common import load_config, load_split, parse_args

GREY = np.array([0.299, 0.587, 0.114], dtype=np.float32)


class FeatureExtractor:
    def __init__(self, cfg: dict):
        f = cfg["features"]
        self.size = tuple(cfg["data"]["image_size"])
        self.hsv_bins = f["hsv_bins"]
        self.lbp_settings = [tuple(x) for x in f["lbp_settings"]]
        self.lbp_grid = f["lbp_grid"]
        self.hog_kw = dict(orientations=f["hog"]["orientations"],
                           pixels_per_cell=tuple(f["hog"]["pixels_per_cell"]),
                           cells_per_block=tuple(f["hog"]["cells_per_block"]),
                           block_norm="L2-Hys", feature_vector=True)

    def load_rgb(self, path) -> np.ndarray:
        with Image.open(path) as image:
            image = image.convert("RGB").resize(self.size)
            return np.asarray(image, dtype=np.float32) / 255.0

    def hog(self, rgb):
        return hog(rgb @ GREY, **self.hog_kw)

    def colour(self, rgb):
        hsv = rgb2hsv(rgb)
        parts = []
        for channel, bins in enumerate(self.hsv_bins):
            hist, _ = np.histogram(hsv[..., channel], bins=bins, range=(0.0, 1.0))
            parts.append(hist / hist.sum())
        parts.append(hsv.reshape(-1, 3).mean(axis=0))
        parts.append(hsv.reshape(-1, 3).std(axis=0))
        return np.concatenate(parts)

    def lbp(self, rgb):
        grey = (rgb @ GREY * 255).astype(np.uint8)
        h, w = grey.shape
        g = self.lbp_grid
        parts = []
        for points, radius in self.lbp_settings:
            codes = local_binary_pattern(grey, points, radius, method="uniform")
            n_bins = points + 2
            for i in range(g):
                for j in range(g):
                    cell = codes[i * h // g:(i + 1) * h // g, j * w // g:(j + 1) * w // g]
                    hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
                    parts.append(hist / max(hist.sum(), 1))
        return np.concatenate(parts)

    def transform(self, paths, feature_set: str) -> np.ndarray:
        rows = []
        for p in paths:
            rgb = self.load_rgb(p)
            parts = [self.hog(rgb)]
            if feature_set == "HOG+Colour+LBP":
                parts += [self.colour(rgb), self.lbp(rgb)]
            rows.append(np.concatenate(parts))
        return np.stack(rows).astype(np.float32)


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    dev = load_split(cfg, ("train", "val"))
    fx = FeatureExtractor(cfg)
    t0 = time.time()
    hog_l, col_l, lbp_l = [], [], []
    for p in dev["crop_path"]:
        rgb = fx.load_rgb(p)
        hog_l.append(fx.hog(rgb)); col_l.append(fx.colour(rgb)); lbp_l.append(fx.lbp(rgb))
    out = cfg["paths"]["results_dir"] / "features_dev.npz"
    np.savez_compressed(out, X_hog=np.stack(hog_l).astype(np.float32),
                        X_colour=np.stack(col_l).astype(np.float32),
                        X_lbp=np.stack(lbp_l).astype(np.float32),
                        y=dev["class_id"].to_numpy(int),
                        groups=dev["visual_group"].astype(str).to_numpy().astype("U"),
                        is_train=(dev["split"] == "train").to_numpy(),
                        is_val=(dev["split"] == "val").to_numpy())
    print(f"Features for {len(dev)} train+val crops in {time.time() - t0:.1f}s -> {out}")
    print("Test split not loaded.")


def load_dev_features(cfg: dict) -> dict:
    d = np.load(cfg["paths"]["results_dir"] / "features_dev.npz", allow_pickle=False)
    sets = {"HOG": d["X_hog"], "HOG+Colour+LBP": np.hstack([d["X_hog"], d["X_colour"], d["X_lbp"]])}
    return dict(sets=sets, y=d["y"], groups=d["groups"], is_train=d["is_train"], is_val=d["is_val"])


if __name__ == "__main__":
    main()
