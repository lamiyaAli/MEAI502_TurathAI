# Full re-run on the original images

We ran the whole PERU28 pipeline again from the saved split and compared the scores with the published ones in [`results/final/`](../final/).
The team ran it in Google Colab and finished it on 23 Dec 2026. The executed notebook is
[`TurathAI_Full_Rerun_Colab.ipynb`](../../notebooks/TurathAI_Full_Rerun_Colab.ipynb); all numbers below come from its saved outputs.

**Result:** the run selected the same two models, and their test scores match the published ones to three decimals.
The largest development difference is 0.005.

**What this shows:** the code gives the published PERU28 scores again.
**What it does not show:** that the models work on new data. The photographs, the split and the test crops are the same as in the paper,
so this is not an independent test. The Saudi pilot was not part of the run.

## Test (macro-F1, 481 crops)

| Model | Published | Re-run | Difference |
|---|---|---|---|
| HOG+Colour+LBP + RBF-SVM | 0.552 | 0.552 | 0.000 |
| MobileNetV2 DL-1 Frozen, no augmentation | 0.670 | 0.670 | 0.000 |

Test accuracy is also the same: 0.561 for the RBF-SVM and 0.674 for MobileNetV2 DL-1.

## Development (macro-F1)

Classical models: mean of grouped 5-fold cross-validation. MobileNetV2: mean of three seeds on the validation split.

| Features, model | Published | Re-run | Difference |
|---|---|---|---|
| HOG+Colour+LBP, RBF-SVM | 0.518 | 0.518 | 0.000 |
| HOG+Colour+LBP, Logistic Regression | 0.486 | 0.485 | -0.001 |
| HOG, RBF-SVM | 0.462 | 0.462 | 0.000 |
| HOG+Colour+LBP, Linear SVM | 0.460 | 0.460 | 0.000 |
| HOG+Colour+LBP, Random Forest | 0.458 | 0.453 | -0.005 |
| HOG+Colour+LBP, Gradient Boosting | 0.445 | 0.444 | -0.001 |
| HOG, Logistic Regression | 0.398 | 0.398 | 0.000 |
| HOG, Gradient Boosting | 0.387 | 0.392 | +0.005 |
| HOG, Random Forest | 0.356 | 0.357 | +0.001 |
| HOG, Linear SVM | 0.344 | 0.344 | 0.000 |
| -, Dummy (Most Frequent) | 0.002 | 0.002 | 0.000 |
| pixels, MobileNetV2 DL-1 Frozen, no augmentation | 0.670 | 0.670 | 0.000 |
| pixels, MobileNetV2 DL-2 Frozen + augmentation | 0.657 | 0.657 | 0.000 |
| pixels, MobileNetV2 DL-3 Fine-tuned top layers + augmentation | 0.664 | 0.663 | -0.001 |

## Run details

- Code: commit `51aff27`. Selected SVM: C = 1.648, gamma = 0.000375, as in the paper.
- The run took more than one session. The saved notebook shows the last one, which reused the features and MobileNetV2 models
  finished earlier in the same run, and 48 of the 100 classical trials.
- Versions in the last session: TensorFlow 2.22.0 (2.21.0 in the paper). Keras and the other nine packages the notebook checks were the same as in the paper.
  The notebook does not show the versions of the earlier session.
- Tuning the classical models took 219 minutes in total (269 minutes in the published run).
- Timing depends on the machine, so the new cost table does not replace the one in the paper.
- `results/final/` was not changed.
