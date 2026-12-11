# Data

Images are **not** stored here (licence and size). Only the saved split is committed.

## Get the dataset
1. Download CHINTEXDB-PERU28 from Mendeley Data: https://doi.org/10.17632/7vb89k93jn.1 (CC BY 4.0).
2. From `CHINTEXDB-PERU28.zip`, extract `Iconography_Chinchero_v2_all.zip`, then extract that into `data/raw/`
   so that `data/raw/Iconography_Chinchero/Iconography_Chinchero/images/` and `.../labels/` exist.
   (Adjust `paths.dataset_root` in `configs/config.yaml` if your layout differs.)
3. `python -m turath.make_crops` rebuilds the exact 2,799 crops into `data/crops/`.

## Saved split (`data/splits/`)
| File | Rows |
|---|---|
| `leakage_aware_split.csv` | 2,799 (all) |
| `train.csv` / `val.csv` / `test.csv` | 1,877 / 441 / 481 |

Columns: `crop_file` (path under `data/crops/`), `source_image`, `class_id`, `class_name`,
`annotation_line` (line in the YOLO label file), `visual_group`, `split`.
Built in P3 (Step 19A, seed 42) after exact-duplicate (SHA-256) and reviewed near-duplicate
(pHash) audits; no visual group appears in more than one split. The original file with Colab
paths is kept as `results/p3_original/P3_leakage_aware_split.csv` (its SHA-256 is in
`P3_frozen_evaluation_protocol.json`).

## Saudi pilot (Sadu + Al-Qatt Al-Asiri)
Built by the team with the Saudi collection notebook (openly licensed Wikimedia Commons photos only: CC0, public domain,
CC BY, CC BY-SA; plus any team photos). Place it at `data/raw/SaudiMotifs/` or point `saudi.dataset_root` to it.
`source_groups.csv` gives each photo a `group_id` (same wall or same textile = same group), used for grouped CV.
Attribution for every photo is in its `ATTRIBUTION.md`; copy that file into this folder when the set is final.
