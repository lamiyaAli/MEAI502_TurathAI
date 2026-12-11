"""Turath AI demo system: upload a motif image, get the predicted PERU28 class.

The model is the MobileNetV2 chosen by the frozen evaluation protocol (P3_final_v2):
DL-1, frozen ImageNet backbone, no augmentation, seed 42 (file P3R_mobilenetv2_DL-1_seed42.keras).
The fine-tuned DL-3 model can be loaded too, for comparison.

Run as a web app (Colab, Hugging Face Spaces or a laptop):
    python app/turath_demo.py --model path/to/P3R_mobilenetv2_DL-1_seed42.keras
Classify images from the command line and save a CSV:
    python app/turath_demo.py --model ... --images img1.jpg img2.jpg --csv predictions.csv
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Class order = class_id 0..27 in data/splits/leakage_aware_split.csv (CHINTEXDB-PERU28).
CLASS_NAMES = [
    "AysaCuty", "Chaska", "ChiliChili", "ChiniPuito", "ChunchuLoraypu", "ChunkuChili", "Churu",
    "Cuty", "IntiPallay", "JakakujSisan", "JuchuyMakiMaki", "Ley", "Llama", "Loraypu", "MakiMaki",
    "NawiAwapa", "PartinJakakuj", "Puntas", "Qenqo", "Qente", "Qeswa", "RakiRaki", "Saqmanacuy",
    "TankeChuru", "TankeJakakuq", "TankeLoraypu", "UnaLoraypu", "Weqontoy",
]
IMAGE_SIZE = (128, 128)          # same as training (configs/config.yaml, data.image_size)
LOW_CONFIDENCE = 0.50            # display rule only: not calibrated or evaluated in the study

# Saved results of the study (results/final/), shown on the model card. Not recomputed here.
MODEL_CARD = """
**What it recognises.** 28 Andean textile motif classes from CHINTEXDB-PERU28 (Chinchero, Peru).
It does **not** know Saudi Sadu or Al-Qatt motifs: a Saudi image will still get the closest Andean class.

**Model.** MobileNetV2 (ImageNet weights) + new softmax head, 128 x 128 input.
DL-1 (frozen backbone) was chosen on validation macro-F1 under the frozen protocol; DL-3 (top layers fine-tuned + augmentation) is offered for comparison.

**Saved results (leakage-aware split, 481 test crops).** DL-1 test macro-F1 0.670, accuracy 0.674.
Best classical model (HOG + Colour + LBP, RBF-SVM) test macro-F1 0.552.
Validation macro-F1 over 3 seeds: DL-1 0.670, DL-3 0.664, so fine-tuning did not help.

**Use it on single-motif crops.** The model was trained on one motif per image (YOLO box crops). A whole textile photo with many motifs will give unreliable answers.

**Confidence.** Softmax scores are not calibrated. "Low confidence" below 50 % is a display rule, not a tested threshold.
"""


def find_model(name: str = "P3R_mobilenetv2_DL-1_seed42.keras", roots=None) -> Path | None:
    """Look for a saved model in the usual places (repo, Colab Drive)."""
    roots = roots or ["models", "results/final/models", "/content/drive/MyDrive/Turath_AI_P3",
                      "/content/drive/MyDrive", "."]
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        hits = sorted(root.rglob(name)) if root.is_dir() else []
        if hits:
            return hits[0]
    return None


class TurathClassifier:
    def __init__(self, model_path: str | os.PathLike):
        import tensorflow as tf
        self.tf = tf
        self.path = Path(model_path)
        self.model = tf.keras.models.load_model(self.path, compile=False)
        n_out = self.model.output_shape[-1]
        assert n_out == len(CLASS_NAMES), f"model has {n_out} outputs, expected {len(CLASS_NAMES)}"

    def preprocess(self, image) -> np.ndarray:
        """Same steps as training: RGB, bilinear resize to 128 x 128, values 0-255.
        The model rescales to [-1, 1] itself (Rescaling layer inside the saved model)."""
        from PIL import Image
        if isinstance(image, (str, os.PathLike)):
            image = Image.open(image)
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        image = np.asarray(image)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        image = image[..., :3]
        x = self.tf.image.resize(image.astype("float32"), IMAGE_SIZE)
        return x.numpy()

    def predict(self, images) -> np.ndarray:
        batch = np.stack([self.preprocess(im) for im in images])
        return self.model.predict(batch, verbose=0)

    def top_k(self, image, k: int = 5) -> dict[str, float]:
        p = self.predict([image])[0]
        order = np.argsort(p)[::-1][:k]
        return {CLASS_NAMES[i]: float(p[i]) for i in order}


def summary_text(scores: dict[str, float], model_label: str) -> str:
    (best, conf), *rest = scores.items()
    lines = [f"### Prediction: **{best}** ({conf:.0%})", f"Model: {model_label}"]
    if conf < LOW_CONFIDENCE:
        lines.append(f"⚠️ **Low confidence.** The model is unsure (top score below {LOW_CONFIDENCE:.0%}). "
                     "Check that the image shows one motif, tightly cropped, or treat the answer as a guess.")
    if rest and conf - rest[0][1] < 0.10:
        lines.append(f"Close second: **{rest[0][0]}** ({rest[0][1]:.0%}).")
    lines.append("_Andean (PERU28) classes only. Saudi Sadu / Al-Qatt motifs are outside the label set._")
    return "\n\n".join(lines)


def classify_files(clf: TurathClassifier, paths, model_label: str) -> pd.DataFrame:
    rows = []
    for path in paths:
        scores = clf.top_k(path, k=3)
        (c1, p1), (c2, p2), (c3, p3) = scores.items()
        rows.append({"file": Path(path).name, "prediction": c1, "confidence": round(p1, 4),
                     "second": c2, "second_conf": round(p2, 4), "third": c3, "third_conf": round(p3, 4),
                     "low_confidence": p1 < LOW_CONFIDENCE, "model": model_label})
    return pd.DataFrame(rows)


def build_ui(models: dict[str, str]):
    """models: {label shown in the dropdown: path to .keras file}. The first one is the default."""
    import gradio as gr
    cache: dict[str, TurathClassifier] = {}

    def get(label):
        if label not in cache:
            cache[label] = TurathClassifier(models[label])
        return cache[label]

    def on_single(image, label):
        if image is None:
            return {}, "Upload an image of one motif first."
        scores = get(label).top_k(image, k=5)
        return scores, summary_text(scores, label)

    def on_batch(files, label):
        if not files:
            return pd.DataFrame(), None
        paths = [f if isinstance(f, str) else f.name for f in files]
        df = classify_files(get(label), paths, label)
        out = Path(tempfile.mkdtemp()) / "turath_predictions.csv"
        df.to_csv(out, index=False)
        return df, str(out)

    labels = list(models)
    with gr.Blocks(title="Turath AI motif classifier") as demo:
        gr.Markdown("# Turath AI | تراث\nHeritage textile-motif recognition (MEAI502 course project). "
                    "Upload a photo of **one** textile motif and the model returns its PERU28 class.")
        model_dd = gr.Dropdown(labels, value=labels[0], label="Model")
        with gr.Tab("Classify one image"):
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type="numpy", label="Motif image (crop to one motif)")
                    btn = gr.Button("Classify", variant="primary")
                with gr.Column():
                    top5 = gr.Label(num_top_classes=5, label="Top 5 classes")
                    msg = gr.Markdown()
            btn.click(on_single, [img, model_dd], [top5, msg])
            img.upload(on_single, [img, model_dd], [top5, msg])
        with gr.Tab("Classify many images"):
            files = gr.File(file_count="multiple", file_types=["image"], label="Motif images")
            run = gr.Button("Classify all", variant="primary")
            table = gr.Dataframe(label="Predictions")
            csv = gr.File(label="Download CSV")
            run.click(on_batch, [files, model_dd], [table, csv])
        with gr.Tab("About the model"):
            gr.Markdown(MODEL_CARD)
    return demo


def default_models() -> dict[str, str]:
    found = {}
    dl1 = os.environ.get("TURATH_MODEL") or find_model("P3R_mobilenetv2_DL-1_seed42.keras") \
        or find_model("DL-1_seed42.keras")
    dl3 = os.environ.get("TURATH_MODEL_DL3") or find_model("P3R_mobilenetv2_DL-3_seed42.keras") \
        or find_model("DL-3_seed42.keras")
    if dl1:
        found["DL-1 frozen MobileNetV2 (selected model)"] = str(dl1)
    if dl3:
        found["DL-3 fine-tuned MobileNetV2 (comparison)"] = str(dl3)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="path to a .keras model (default: search models/ and Drive)")
    ap.add_argument("--images", nargs="*", help="classify these images instead of starting the web app")
    ap.add_argument("--csv", default="turath_predictions.csv")
    ap.add_argument("--share", action="store_true", help="public Gradio link (Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    models = {"Custom model": args.model} if args.model else default_models()
    if not models:
        raise SystemExit("No model found. Pass --model path/to/P3R_mobilenetv2_DL-1_seed42.keras")
    if args.images:
        label, path = next(iter(models.items()))
        df = classify_files(TurathClassifier(path), args.images, label)
        df.to_csv(args.csv, index=False)
        print(df.to_string(index=False))
        print("Saved", args.csv)
        return
    build_ui(models).launch(share=args.share, server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
