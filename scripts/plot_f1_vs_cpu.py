"""Figure 3 of the paper: validation macro-F1 against CPU time per crop.

Reads the saved timing table; nothing is timed or trained here.
    python scripts/plot_f1_vs_cpu.py
Output: paper_ieee/fig_f1_vs_cpu_time.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TIMING = ROOT / "results/final/revision_dec17/colab_outputs/R3_cpu_timing.csv"
REBUILT_MS = 11.590  # DL-1 rebuilt with the same weights (diagnostic, revision_dec17/R3_cpu_timing.csv)
LABELS = {  # model: (label, x offset, y offset, alignment), offsets in points
    "HOG+Colour+LBP + RBF-SVM": ("RBF-SVM (HCL)", 6, 0, "left"),
    "HOG+Colour+LBP + Logistic Regression": ("LogReg (HCL)", -6, 3, "right"),
    "HOG + RBF-SVM": ("RBF-SVM (HOG)", 0, -8, "center"),
    "HOG + Logistic Regression": ("LogReg (HOG)", 6, 1, "left"),
    "MobileNetV2 DL-1 Frozen, no augmentation": ("DL-1 saved", -2, 6, "right"),
    "MobileNetV2 DL-2 Frozen + augmentation": ("DL-2", -4, -8, "right"),
    "MobileNetV2 DL-3 Fine-tuned top layers + augmentation": ("DL-3", -5, 4, "right"),
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
t = pd.read_csv(TIMING)
fig, ax = plt.subplots(figsize=(3.5, 2.1))
for family, marker, colour, label in [("classical", "o", "#808080", "Classical (features + model)"),
                                      ("deep", "s", "#1F4E79", "MobileNetV2 (saved models)")]:
    s = t[t["family"] == family]
    ax.scatter(s["total_ms_per_crop"], s["val_macro_f1"], marker=marker, c=colour, s=17, label=label, zorder=3)
dl1 = t[t["Model"].str.contains("DL-1")].iloc[0]
ax.scatter([REBUILT_MS], [dl1["val_macro_f1"]], marker="D", s=20, facecolors="white", edgecolors="#C0392B",
           label="DL-1 rebuilt (diagnostic)", zorder=4)
ax.annotate("", xy=(REBUILT_MS * 1.1, dl1["val_macro_f1"]), xytext=(dl1["total_ms_per_crop"] * .92, dl1["val_macro_f1"]),
            arrowprops={"arrowstyle": "->", "ls": "--", "color": "#C0392B", "lw": .8})
for _, r in t.iterrows():
    if r["Model"] in LABELS:
        text, dx, dy, ha = LABELS[r["Model"]]
        ax.annotate(text, (r["total_ms_per_crop"], r["val_macro_f1"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=6.2)
ax.set_xscale("log"); ax.set_xlim(2.5, 160); ax.set_ylim(.33, .72)
ax.set_xticks([3, 10, 30, 100], ["3", "10", "30", "100"]); ax.minorticks_off()
ax.set_xlabel("CPU time per crop (ms, log scale)"); ax.set_ylabel("Validation macro-F1")
ax.grid(alpha=.35, lw=.4); ax.legend(fontsize=6, loc="lower right")
fig.tight_layout(pad=.3)
fig.savefig(ROOT / "paper_ieee/fig_f1_vs_cpu_time.pdf")
