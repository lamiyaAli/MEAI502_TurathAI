"""Figure 3 of the conference paper: validation macro-F1 against CPU time per crop (run of 29 Dec 2026).

Reads the saved tables; nothing is timed or trained here. MobileNetV2 scores are ten-seed means.
    python scripts/plot_f1_vs_cpu_dec29.py
Output: results/seeds_timing_dec29/fig_f1_vs_cpu_time.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "results/seeds_timing_dec29"
LABELS = {  # model: (label, x offset, y offset, alignment), offsets in points
    "HOG+Colour+LBP + RBF-SVM": ("RBF-SVM (HCL)", 6, 0, "left"),
    "HOG+Colour+LBP + Logistic Regression": ("LogReg (HCL)", -6, 3, "right"),
    "HOG + RBF-SVM": ("RBF-SVM (HOG)", 0, 8, "center"),
    "HOG + Logistic Regression": ("LogReg (HOG)", -4, 7, "left"),
    "DL-1": ("DL-1 frozen", 6, 3, "left"),
    "DL-2": ("DL-2 + augmentation", 6, -5, "left"),
    "DL-3": ("DL-3 + fine-tuning", -6, 0, "right"),
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
t = pd.read_csv(FOLDER / "cpu_timing.csv")
t["key"] = t["Model"].str.extract(r"(DL-\d)")[0].fillna(t["Model"])
ten_seeds = pd.read_csv(FOLDER / "seeds_runs.csv").groupby("Model")["Validation Macro-F1"].mean()
t["f1"] = t["key"].map(ten_seeds).fillna(t["val_macro_f1_three_seeds"])

fig, ax = plt.subplots(figsize=(3.5, 2.1))
for family, marker, colour, label in [("classical", "o", "#808080", "Classical (features + model)"),
                                      ("deep", "s", "#1F4E79", "MobileNetV2 (ten-seed mean)")]:
    s = t[t["family"] == family]
    ax.scatter(s["total_ms_per_crop"], s["f1"], marker=marker, c=colour, s=17, label=label, zorder=3)
for _, r in t[t["key"].isin(LABELS)].iterrows():
    text, dx, dy, ha = LABELS[r["key"]]
    ax.annotate(text, (r["total_ms_per_crop"], r["f1"]), xytext=(dx, dy),
                textcoords="offset points", ha=ha, va="center", fontsize=6.2)
ax.set_xscale("log"); ax.set_xlim(2.5, 60); ax.set_ylim(.33, .72)
ax.set_xticks([3, 5, 10, 20, 50], ["3", "5", "10", "20", "50"]); ax.minorticks_off()
ax.set_xlabel("CPU time per crop (ms, log scale)"); ax.set_ylabel("Validation macro-F1")
ax.grid(alpha=.35, lw=.4); ax.legend(fontsize=6, loc="lower right")
fig.tight_layout(pad=.3)
fig.savefig(FOLDER / "fig_f1_vs_cpu_time.pdf")
