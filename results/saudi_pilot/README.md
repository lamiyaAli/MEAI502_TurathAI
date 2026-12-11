Outputs of `python -m turath.saudi_pilot` go here (crops/ is git-ignored).

`transfer_comparison.csv`: exploratory transfer check. The same Saudi crops are embedded with frozen HOG+Colour+LBP,
ImageNet MobileNetV2 (A) and the PERU28 fine-tuned MobileNetV2 DL-3 without its 28-class head (B,
`saudi.transfer_model`). Columns: cross-group 1-NN same motif / craft with chance rates, and, when the craft or motif
task runs, macro-F1 of a fixed logistic-regression head (C=1) on the same grouped folds.
