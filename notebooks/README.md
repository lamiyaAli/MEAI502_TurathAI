# Notebooks

**Start here:** `TurathAI_Conference_Revision_Colab.ipynb` is the final notebook (21 Dec 2026, saved with its outputs).
It covers the previous test exposure, the visual-group bootstrap and the stricter exploratory evaluation reported in the paper.
Its results are in [`results/final/revision_dec21/`](../results/final/revision_dec21/).

To re-run the study, open `TurathAI_Full_Rerun_Colab.ipynb` in Colab with a GPU and press Run all, or use the scripts with the steps in the [main README](../README.md).
The other notebooks are records of our work. Most of them read images and saved models from our Google Drive, so they do not run as they are in another account.

| Notebook | Role | Saved outputs |
|---|---|---|
| `TurathAI_Conference_Revision_Colab.ipynb` | **Final.** Conference revision experiments | Yes |
| `TurathAI_Full_Rerun_Colab.ipynb` | Runs the repository scripts on the original images, continues after a disconnect, and compares the scores with the published ones | Yes, run on the original images (23 Dec). Scores: [`results/reproducibility/`](../results/reproducibility/) |
| `TurathAI_Seeds_and_Timing_Colab.ipynb` | Ten seeds for the three MobileNetV2 versions, and CPU timing with a corrected DL-1 file (validation crops only) | Yes, run on the original images (29 Dec). Results: [`results/seeds_timing_dec29/`](../results/seeds_timing_dec29/) |
| `TurathAI_MEAI502_P3_FINAL.ipynb` | Main PERU28 study: data audit, grouped split, model tuning, test (protocol v2), cost and errors (11 Dec), final checks in Step 27 (12 Dec) | Yes, except the cells listed below |
| `TurathAI_P4_Evidence_Colab.ipynb` | Rebuilds the P4 tables and figures from saved files | Yes |
| `TurathAI_Saudi_Motifs_Collection.ipynb` | Saudi pilot: photo search, licence filter, review, labelling, counts | Yes |
| `TurathAI_Saudi_Pilot_Colab.ipynb` | Saudi pilot: feasibility, transfer check, Sadu vs Al-Qatt | Yes |
| `TurathAI_Revision_Dec17_Colab.ipynb` | Earlier revision (17 Dec): CPU timing, random vs grouped split, new-photo test | No. Results are in [`results/final/revision_dec17/`](../results/final/revision_dec17/) |
| `TurathAI_Demo_System_Colab.ipynb` | Demo app: classifies an uploaded motif photo with the saved DL-1 model | No. Run all cells to start the app |
| `TurathAI_MEAI502_final.ipynb` | Older copy of the main study (11 Dec), kept for history. Use `P3_FINAL` instead | Same gaps as `P3_FINAL` |

## Things to know when reading them

- **The red error under Step 23B is expected.** `TurathAI_MEAI502_P3_FINAL.ipynb` and `TurathAI_MEAI502_final.ipynb` both show
  `AssertionError: Final test output already exists. Do not rerun the held-out evaluation.`
  Step 23B had already been run, and this guard stops the test from being run again. It is not a failed experiment.
- **Some cells in those two notebooks have no saved output:** Steps 12, 14B, 15, 16, 17B, 17C, 18A to 18C, 19A, 20A, 20B, 21 and 23A.
  The split they lead to is in `data/splits/`, and the final results are in `results/final/`.
- **Steps 8 to 16 are an early exploratory phase** on the first split. The later steps replace them.
- **The test was used twice:** once in Step 23B and once under protocol v2 (Step 26F). The paper states that it is not fully unseen.
- **The 17 Dec new-photo test is no longer reported.** A stricter review showed that its photos were not independent; the paper explains this.
