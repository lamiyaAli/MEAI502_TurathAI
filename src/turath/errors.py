"""Error analysis with real examples, from the one-time test predictions.

Reads test_predictions.csv (written by evaluate_test); nothing is retrained.
    python -m turath.errors --config configs/config.yaml
Outputs: error_pairs_<model>.csv, error_examples_<model>.png,
error_by_group.csv, models_agree.csv. The team writes the 2-4 error patterns.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .common import class_names, load_config, parse_args

TOP_PAIRS, PER_PAIR = 4, 4


def main() -> None:
    cfg = load_config(parse_args(__doc__).config)
    out = cfg["paths"]["results_dir"]
    names = class_names(cfg)
    df = pd.read_csv(out / "test_predictions.csv")
    df["crop_path"] = [str(cfg["paths"]["crops_dir"] / f) for f in df["crop_file"]]
    y = df["class_id"].to_numpy()
    for col, label in [("classical_pred", "classical"), ("deep_pred", "mobilenetv2")]:
        wrong = df[df[col] != y]
        pairs = (wrong.groupby(["class_id", col]).size().rename("Errors").reset_index()
                 .sort_values("Errors", ascending=False))
        pairs["True"] = pairs["class_id"].map(lambda c: names[c])
        pairs["Predicted"] = pairs[col].map(lambda c: names[c])
        pairs[["True", "Predicted", "Errors"]].to_csv(out / f"error_pairs_{label}.csv", index=False)
        print(f"{label}: {len(wrong)}/{len(df)} wrong")
        if pairs.empty:   # no mistakes, so there is nothing to draw
            continue
        top = pairs.head(TOP_PAIRS)
        fig, axes = plt.subplots(len(top), PER_PAIR, figsize=(2.2 * PER_PAIR, 2.4 * len(top)))
        axes = np.atleast_2d(axes)
        for r, (_, pr) in enumerate(top.iterrows()):
            ex = wrong[(wrong["class_id"] == pr["class_id"]) & (wrong[col] == pr[col])].head(PER_PAIR)
            for c in range(PER_PAIR):
                ax = axes[r, c]; ax.axis("off")
                if c < len(ex):
                    with Image.open(ex.iloc[c]["crop_path"]) as im:
                        ax.imshow(im.convert("RGB"))
                    ax.set_title(f"{pr['True']}\n-> {pr['Predicted']}", fontsize=7)
        fig.suptitle(f"Most frequent test errors ({label})", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"error_examples_{label}.png", dpi=150); plt.close(fig)
        print(pairs[["True", "Predicted", "Errors"]].head(8).to_string(index=False))
    (df.assign(classical_wrong=df["classical_pred"] != y, deep_wrong=df["deep_pred"] != y)
       .groupby("visual_group").agg(crops=("class_id", "size"), classical_errors=("classical_wrong", "sum"),
                                    deep_errors=("deep_wrong", "sum"))
       .sort_values("deep_errors", ascending=False).to_csv(out / "error_by_group.csv"))
    pd.crosstab(pd.Series(df["classical_pred"] == y, name="classical correct"),
                pd.Series(df["deep_pred"] == y, name="MobileNetV2 correct")).to_csv(out / "models_agree.csv")


if __name__ == "__main__":
    main()
