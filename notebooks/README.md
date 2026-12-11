# Notebooks

`TurathAI_MEAI502_final.ipynb` is the executed Colab run of 11 Dec 2026 (outputs saved), the full history: data audit, leakage-aware split (Steps 1-25),
the revised experiments (Steps 26A-26F) and the cost table and error analysis (26G-26H).
Steps 8-16 are the superseded exploratory phase (kept for transparency).

The scripts in `src/turath/` are the clean, top-to-bottom version of Steps 7A and 26A-26H and are what the
README run steps use. Before committing, run the notebook once top to bottom in Colab (Runtime > Restart and run all)
so the saved outputs match `results/final/`.

`TurathAI_Saudi_Motifs_Collection.ipynb` is the executed Saudi pilot collection notebook (Wikimedia Commons / Openverse
search, licence filter, visual review, team's own photos, YOLO labelling, step S8 counts). Its output folder
`DataSet/SaudiMotifs` is what `src/turath/saudi_pilot.py` reads. A preview of the labelled boxes is in
`results/saudi_pilot/label_preview.jpg`.

`TurathAI_Saudi_Pilot_Colab.ipynb` runs `saudi_pilot` (feasibility, transfer check with the PERU28 DL-3 model, and grouped-CV classification when the counts allow) and `summarize` in Colab.
- `TurathAI_Demo_System_Colab.ipynb`: demo system. Run all, get a public link to a web app that classifies an uploaded motif image with the saved DL-1 model.
