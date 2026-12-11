"""Hugging Face Spaces entry point. Put the .keras files in models/ next to this file."""
from turath_demo import build_ui, default_models

models = default_models()
if not models:
    raise SystemExit("Upload models/P3R_mobilenetv2_DL-1_seed42.keras to this Space.")
demo = build_ui(models)

if __name__ == "__main__":
    demo.launch()
