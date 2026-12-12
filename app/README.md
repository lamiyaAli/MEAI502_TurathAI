# Turath AI demo system

A small working system on top of the study: upload a photo of one textile motif (or several images at once) and get the predicted
CHINTEXDB-PERU28 class, the top 5 scores, and a low-confidence warning. It uses the saved model chosen by the
frozen protocol (DL-1, frozen MobileNetV2, seed 42). Nothing is retrained and the test split is not opened.

![How Turath AI works: offline training and fair evaluation on PERU28 (1,358 photos in the dataset, 878 used, 2,799 crops), then the online demo](how_it_works.png)

## Run it

| Where | How |
|---|---|
| Google Colab (easiest) | Open `notebooks/TurathAI_Demo_System_Colab.ipynb`, `Runtime > Run all`, allow Drive. It finds `P3R_mobilenetv2_DL-1_seed42.keras` in your Drive and prints a public `gradio.live` link. CPU is enough. |
| Laptop | `pip install tensorflow==2.21.0 gradio pandas Pillow` then `python app/turath_demo.py --model path/to/P3R_mobilenetv2_DL-1_seed42.keras` and open http://localhost:7860 |
| Command line, many images | `python app/turath_demo.py --model ... --images crops/*.jpg --csv predictions.csv` |
| Hugging Face Spaces (permanent link) | Create a Gradio Space, upload the files in `app/hf_space/`, and put the `.keras` file(s) in its `models/` folder. |

The model files are not in the repo (10 MB and 23 MB). They are in the team Drive (`P3_revision` folder).

## How it works

The diagram above shows both parts: (A) offline training and fair evaluation on PERU28 (the dataset has 1,358 photos; the 2,799 crops come from 878 of them), which produces the saved DL-1 model; (B) the online demo, which loads that model once at start-up.

1. **Interface.** Gradio web app with three tabs: one image, many images (table + CSV download), model card.
2. **Pre-processing.** Exactly as in training (`src/turath/deep.py`): RGB, `tf.image.resize` to 128 x 128, values
   0-255. The saved model contains its own `Rescaling` layer to [-1, 1].
3. **Inference.** The saved Keras model returns 28 softmax scores. DL-3 (fine-tuned) can be picked for comparison.
4. **Output.** Top-5 classes with scores. A low-confidence warning shows when the top score is below 50 %,
   and a "close second" note when the top two are within 10 points. These thresholds are display rules only; calibration was not studied.

## Checks done

- Loaded both saved models with TensorFlow 2.21; 28 outputs each. The training run used Keras 3.15.1 (pinned in `requirements.txt`); this load check ran on Keras 3.16 and also worked.
- Re-classified the 14 tiles of the saved figure `P3R_error_examples_MobileNetV2_DL_1...png` (known DL-1 test errors).
  10/14 got the same wrong label that the study recorded, including every confident one; the 4 misses were close
  ties (top score 0.26-0.41). The tiles are re-rendered from a plot, so exact agreement is not expected. This confirms the
  pre-processing matches training, and also shows how sensitive low-confidence predictions are to small crop changes.
- Gradio app tested end to end (single image, batch CSV, both models).

## Limits (say these in the paper and the presentation)

- Knows only the 28 Andean PERU28 motif classes. A Saudi Sadu or Al-Qatt photo still gets an Andean label.
  The Saudi pilot (Stage 2) is a feasibility study; no Saudi classifier is deployed.
- Trained on single-motif crops. Whole textile photos with many motifs give unreliable answers.
- Expected quality is the study's test result: macro-F1 0.670, accuracy 0.674 on 481 held-out crops; about 1 in 3
  predictions is wrong, and some classes (e.g. Chaska, NawiAwapa) are often confused.
- Scores are not calibrated probabilities.

_AI use: the demo code, notebook, diagram and this README were drafted with Claude (Anthropic) and must be
listed in the AI-use statement._
