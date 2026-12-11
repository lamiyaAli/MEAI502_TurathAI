"""Rebuild the 2,799 motif crops listed in the saved split (P3 Step 7A logic).

Each split row names its source image and YOLO annotation line, so the crops
are rebuilt exactly, with no random sampling:
    python -m turath.make_crops --config configs/config.yaml
"""
from __future__ import annotations

import math

import pandas as pd
from PIL import Image

from .common import load_config, parse_args


def box_from_line(line: str):
    parts = line.split()
    values = [float(v) for v in parts[1:]]
    if len(values) == 4:
        xc, yc, w, h = values
        return xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
    if len(values) >= 6 and len(values) % 2 == 0:
        xs, ys = values[0::2], values[1::2]
        return min(xs), min(ys), max(xs), max(ys)
    raise ValueError(f"Unsupported annotation: {line!r}")


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    root = cfg["paths"]["dataset_root"]
    out = cfg["paths"]["crops_dir"]
    size = tuple(cfg["data"]["image_size"])
    split = pd.read_csv(cfg["paths"]["split_csv"])
    assert (root / "images").is_dir(), f"Images not found under {root}"

    made = 0
    for source, rows in split.groupby("source_image"):
        lines = (root / "labels" / f"{source.rsplit('.', 1)[0]}.txt").read_text(
            encoding="utf-8").splitlines()
        with Image.open(root / "images" / source) as img:
            img = img.convert("RGB")
            width, height = img.size
            for _, row in rows.iterrows():
                line = lines[int(row["annotation_line"]) - 1]
                assert int(line.split()[0]) == int(row["class_id"]), row["crop_file"]
                x1, y1, x2, y2 = box_from_line(line)
                pixels = (max(0, int(x1 * width)), max(0, int(y1 * height)),
                          min(width, math.ceil(x2 * width)),
                          min(height, math.ceil(y2 * height)))
                crop = img.crop(pixels).resize(size, Image.Resampling.BILINEAR)
                target = out / row["crop_file"]
                target.parent.mkdir(parents=True, exist_ok=True)
                crop.save(target, quality=85)
                made += 1
    print(f"Rebuilt {made} crops in {out} (expected {len(split)}).")


if __name__ == "__main__":
    main()
