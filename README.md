# Turath AI | تراث

**Heritage Motif Recognition with Scarce Data: A Leakage-Controlled Benchmark and a Saudi Pilot**

Lamiya Ali and Asayil Alghamdi, Effat University. Supervisor: Dr. Naila Marir. Conference version (IntelliSecAI 2027, IEEE format):
[paper_ieee/main.tex](paper_ieee/main.tex). Final revision notebook (executed, 21 Dec): [notebooks/TurathAI_Conference_Revision_Colab.ipynb](notebooks/TurathAI_Conference_Revision_Colab.ipynb)
([open in Colab](https://colab.research.google.com/github/lamiyaAli/MEAI502_TurathAI/blob/main/notebooks/TurathAI_Conference_Revision_Colab.ipynb)), results in
[results/final/revision_dec21/](results/final/revision_dec21/). Earlier revision experiments: [notebooks/TurathAI_Revision_Dec17_Colab.ipynb](notebooks/TurathAI_Revision_Dec17_Colab.ipynb),
[results/final/revision_dec17/](results/final/revision_dec17/).

**Paper:** [docs/1_Paper.pdf](docs/1_Paper.pdf) · **Website:** https://lamiyaali.github.io/MEAI502_TurathAI/ · **Slides:** [docs/2_Slides.pdf](docs/2_Slides.pdf) ([PowerPoint](docs/2_Slides.pptx)) · **Poster:** [docs/5_Poster.pdf](docs/5_Poster.pdf)

**Final package (Milestone 5)**

| Deliverable | File |
|---|---|
| 1. Paper (IEEE, IntelliSecAI 2027) | [docs/1_Paper.pdf](docs/1_Paper.pdf) · LaTeX: [paper_ieee/](paper_ieee/) · Response to feedback: [docs/0_Response_to_feedback.pdf](docs/0_Response_to_feedback.pdf) · Earlier ACL course version: [paper/main_draft.tex](paper/main_draft.tex) |
| 2. Slides (13 slides, 10-min talk, plus 1 backup slide) | [docs/2_Slides.pdf](docs/2_Slides.pdf) · [docs/2_Slides.pptx](docs/2_Slides.pptx) |
| 3. Links | [docs/3_Links.txt](docs/3_Links.txt) |
| 4. Appendix (feedback table, contributions, AI-use statement) | [docs/4_Appendix.pdf](docs/4_Appendix.pdf) |
| 5. Poster (optional, A1) | [docs/5_Poster.pdf](docs/5_Poster.pdf) |
| Milestones P1, P2 (final) | [reports/final/](reports/final/) |
| P4 evidence (not submitted earlier, included here) | [reports/P4_evidence/](reports/P4_evidence/) · [notebooks/TurathAI_P4_Evidence_Colab.ipynb](notebooks/TurathAI_P4_Evidence_Colab.ipynb) |
| P3 final notebook | [notebooks/TurathAI_MEAI502_P3_FINAL.ipynb](notebooks/TurathAI_MEAI502_P3_FINAL.ipynb) |
| Diagrams | [fair-test architecture](docs/assets/fair_test_architecture.png) · [how the system works](docs/assets/how_it_works.png) |

**Question.** Which method works best with little labelled data when the test is fair, and is there enough open
Saudi data to use it? Stage 1 answers the first part on CHINTEXDB-PERU28 (28 Andean textile motif classes,
CC BY 4.0). Stage 2 answers the second part with a search for open Sadu and Al-Qatt Al-Asiri photographs.

**Main result.** On 2,799 crops from 28 Andean motif classes, frozen MobileNetV2 reached a test macro-F1 of 0.670,
against 0.552 for the best classical model (HOG+colour+LBP, RBF-SVM). A bootstrap over 127 photograph groups gives a
gap of 0.118 (95% interval 0.058 to 0.216); part of this test was seen in earlier development, and a stricter check on 179 crops from unused photographs (8 classes) was not independent. Fine-tuning changed validation macro-F1 by -0.005 (95% interval -0.091 to
0.080), so three seeds did not show a reliable gain. Our search for open Saudi images gave 15 usable labelled
photographs and 87 crops, which is too few to train a motif classifier; a Sadu-vs-Al-Qatt check gave pooled macro-F1
0.64 to 0.72 (Dummy 0.28). Files: `results/final/ladder.csv`, `results/final/test_results.csv`, `results/final/colab_step26/`, `results/saudi_pilot/`.

## Quick start (reproduce the main result)

```bash
git clone https://github.com/lamiyaAli/MEAI502_TurathAI && cd MEAI502_TurathAI
pip install -r requirements.txt
# 1. download CHINTEXDB-PERU28 into data/raw/ (see data/README.md)
# 2. run everything (GPU needed for the deep step, e.g. Colab T4):
bash scripts/run_all.sh
```

The run writes to `results/rerun/` and never changes `results/final/`, which holds the numbers in the paper. Its last step
prints your scores next to the published ones. For a second run, choose a new folder:
`RESULTS_DIR=results/rerun2 bash scripts/run_all.sh`. Small differences are expected on another GPU.

Our own full re-run (23 Dec 2026) selected the same two models and gave the same test scores to three decimals:
[`results/reproducibility/`](results/reproducibility/). It uses the same photographs and split, so it is not an independent test.

On Colab, the easiest way is [`notebooks/TurathAI_Full_Rerun_Colab.ipynb`](https://colab.research.google.com/github/lamiyaAli/MEAI502_TurathAI/blob/main/notebooks/TurathAI_Full_Rerun_Colab.ipynb):
it runs these steps, saves to Google Drive and continues after a disconnect. By hand: `!git clone ...`, `%cd MEAI502_TurathAI`, `!pip install -r requirements.txt`, put the dataset in `data/raw/`,
then `!bash scripts/run_all.sh`. Each step can also run alone:
`TURATH_RESULTS_DIR=results/rerun PYTHONPATH=src python -m turath.<step>`. The paper's bootstrap interval comes from
`python scripts/grouped_bootstrap.py` (saved predictions only, no dataset or GPU).

| Step | Command | Time (approx.) |
|---|---|---|
| 1 | `turath.make_crops` rebuilds the 2,799 crops from the saved split | minutes |
| 2 | `turath.features` HOG, HSV colour, LBP for train + val | minutes |
| 3 | `turath.classical` 5 models × 2 feature sets × 10 trials, 5-fold grouped CV | about 3.5 to 4.5 hours of tuning on Colab (saved logs); continues if interrupted |
| 4 | `turath.deep` MobileNetV2 DL-1/2/3 × 3 seeds | GPU |
| 5 | `turath.evaluate_test` test evaluation, once per results folder | minutes |
| 6-8 | `turath.cost`, `turath.errors`, `turath.summarize` | minutes |
| 9 | `turath.saudi_pilot` Saudi pilot, grouped 3-fold CV (runs only if the Saudi data is present) | GPU for MobileNetV2 |

**Saudi pilot data.** Build it with the Saudi collection notebook (Wikimedia Commons, makesense.ai labels). It writes
`DataSet/SaudiMotifs/` (images/, labels/, classes_name.yaml, source_groups.csv, ATTRIBUTION.md). Copy it to
`data/raw/SaudiMotifs/` or set `saudi.dataset_root` in the config to its Drive path
(`/content/drive/MyDrive/Turath_AI_P3/DataSet/SaudiMotifs`). Commit `ATTRIBUTION.md` and `source_groups.csv`, and link the
images; do not re-upload photos whose licence requires attribution without it.

When it reads `results/final/`, `summarize` writes the paper tables (`paper/generated/`) and website numbers
(`docs/assets/results.json`); a re-run keeps its own copies in `results/rerun/summary/`. So the paper, slides and site cannot drift from the saved results.

Smoke test without the dataset or a GPU: `PYTHONPATH=src python tests/smoke_test.py`.

## Demo system (try the model)

Upload a photo of one motif and get the predicted class with confidence: open
`notebooks/TurathAI_Demo_System_Colab.ipynb` in Colab and Run all (needs `P3R_mobilenetv2_DL-1_seed42.keras` in Drive),
or `python app/turath_demo.py --model path/to/model.keras`. Details, architecture and limits: [`app/README.md`](app/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `configs/config.yaml` | all paths, seeds (split 42; classical 42; deep 42, 123, 2026) and settings |
| `data/splits/` | saved leakage-aware split (train 1,877 / val 441 / test 481) |
| `src/turath/` | crops, features, classical models, MobileNetV2, test evaluation, cost, errors, summary |
| `app/` | demo system: Gradio web app + CLI (`turath_demo.py`), Hugging Face Space files, architecture figure |
| `notebooks/` | full Colab notebook (P3 history + final experiments) |
| `results/p3_original/` | P3 evidence: audits, split, baselines, protocol v1 test |
| `results/final/` | final experiment outputs (see its README) |
| `results/reproducibility/` | full re-run on the original images, compared with `results/final/` |
| `results/seeds_timing_dec29/` | ten MobileNetV2 seeds and CPU timing with a corrected DL-1 file |
| `results/saudi_pilot/` | Saudi pilot outputs: dataset_summary, dropped_classes, fold/pilot results, per-class, confusion |
| `paper/` | Earlier ACL draft, superseded by `paper_ieee/`; `generated/` is written by `summarize` |
| `docs/` | GitHub Pages website |
| `reports/` | revised P1 proposal and P2 review / datasheet |

## Fair-test rules

- Split by visual group: exact duplicates and reviewed near-duplicates share a group; no group crosses splits.
- All tuning and selection on train + val (grouped CV / validation); scaler and PCA fitted inside each fold.
- Same 10-trial budget and same folds for every classical model; `class_weight="balanced"`.
- The final models were evaluated once on the test split. It is not fully unseen: it was used once before in P3, and 277 of its
  481 crops were in training and 90 in validation of our first split.

## Data and licence

Data: CHINTEXDB-PERU28, Farfan Enriquez et al. (2026), *Data in Brief* 66:112835, Mendeley DOI
[10.17632/7vb89k93jn.1](https://doi.org/10.17632/7vb89k93jn.1), CC BY 4.0. Images are not redistributed here.
The motifs are the cultural heritage of Chinchero weaving communities. Code: MIT (see `LICENSE`).
