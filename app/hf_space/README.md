---
title: Turath AI Motif Classifier
emoji: 🧶
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
---

# Turath AI | تراث : motif classifier demo

MEAI502 course project (Effat University). Upload a photo of one textile motif and get the predicted
CHINTEXDB-PERU28 class (28 Andean motif classes) from the MobileNetV2 model chosen in the study.

**Before it runs:** upload `P3R_mobilenetv2_DL-1_seed42.keras` (about 10 MB) into the `models/` folder of this Space.
`P3R_mobilenetv2_DL-3_seed42.keras` (about 23 MB) is optional and adds the comparison model.

Scope: Andean PERU28 classes only. Saudi Sadu / Al-Qatt motifs are outside the label set.
Data: CHINTEXDB-PERU28, Farfan Enriquez et al. (2026), CC BY 4.0, DOI 10.17632/7vb89k93jn.1.
