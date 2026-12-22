"""Show a re-run next to the published numbers in results/final/ (macro-F1).
Usage: python scripts/compare_with_published.py results/rerun
Writes <folder>/comparison_with_published.csv. Small differences are expected on another GPU."""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PUBLISHED = REPO / "results" / "final"


def scores(folder: Path) -> pd.Series:
    ladder = pd.read_csv(folder / "ladder.csv")
    key = "development | " + ladder["Features"] + " | " + ladder["Model"]
    test = pd.read_csv(folder / "test_results.csv")
    # The published file writes "MobileNetV2: DL-1 ...", the script writes "MobileNetV2 DL-1 ...".
    test_key = "test | " + test["Model"].str.replace("MobileNetV2:", "MobileNetV2", regex=False)
    out = pd.concat([pd.Series(ladder["Macro-F1 mean"].to_numpy(), index=key),
                     pd.Series(test["Test Macro-F1"].to_numpy(), index=test_key)])
    return out[~out.index.str.contains("Reference v1")]


rerun = Path(sys.argv[1])
table = pd.DataFrame({"published": scores(PUBLISHED), "rerun": scores(rerun)})
table["difference"] = table["rerun"] - table["published"]
table.to_csv(rerun / "comparison_with_published.csv", index_label="score")
print(table.round(3).to_string())
