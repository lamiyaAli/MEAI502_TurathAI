"""CPU smoke test on synthetic images (no dataset, no TensorFlow needed).

Builds a fake YOLO dataset and split in a temp folder, then runs
make_crops -> features -> classical -> cost -> errors -> saudi_pilot with a tiny budget.
    PYTHONPATH=src python tests/smoke_test.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)
N_CLASSES, PER_CLASS = 28, 6

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    root = tmp / "raw"; (root / "images").mkdir(parents=True); (root / "labels").mkdir()
    rows = []
    for k in range(N_CLASSES * PER_CLASS):
        cls = k % N_CLASSES
        img = (rng.random((96, 96, 3)) * 40 + np.array([cls * 9 % 255, 80, 160])).clip(0, 255).astype("uint8")
        name = f"{k:04d}_img.jpg"
        Image.fromarray(img).save(root / "images" / name)
        (root / "labels" / f"{k:04d}_img.txt").write_text(f"{cls} 0.5 0.5 0.6 0.6\n")
        split = ["train", "train", "train", "train", "val", "test"][k // N_CLASSES]
        rows.append({"crop_file": f"class_{cls:02d}/{k:04d}_img_box_0001.jpg", "source_image": name,
                     "class_id": cls, "class_name": f"C{cls}", "annotation_line": 1,
                     "visual_group": name, "split": split})
    pd.DataFrame(rows).to_csv(tmp / "split.csv", index=False)
    cfg = yaml.safe_load((REPO / "configs" / "config.yaml").read_text())
    cfg["paths"] = {"dataset_root": str(root), "class_yaml": str(root / "x.yaml"),
                    "crops_dir": str(tmp / "crops"), "split_csv": str(tmp / "split.csv"),
                    "results_dir": str(tmp / "results")}
    cfg["data"]["expected_counts"] = {"train": 4 * N_CLASSES, "val": N_CLASSES, "test": N_CLASSES}
    cfg["classical"].update(n_trials=1, n_folds=3, gb_pca_components=8)
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    env = {"PYTHONPATH": str(REPO / "src")}
    import os
    env = {**os.environ, **env}
    for step in ["make_crops", "features", "classical", "cost"]:
        print(f"--- {step}")
        subprocess.run([sys.executable, "-m", f"turath.{step}", "--config", str(tmp / "cfg.yaml")],
                       check=True, env=env, cwd=REPO)
    # fake one-time test predictions, then the error analysis step
    sp = pd.read_csv(tmp / "split.csv"); te = sp[sp["split"] == "test"].copy()
    te["classical_pred"] = rng.integers(0, N_CLASSES, len(te)); te["deep_pred"] = te["class_id"]
    te.loc[te.index[:5], "deep_pred"] = (te["class_id"].iloc[:5] + 1) % N_CLASSES
    te.to_csv(tmp / "results" / "test_predictions.csv", index=False)
    print("--- errors")
    subprocess.run([sys.executable, "-m", "turath.errors", "--config", str(tmp / "cfg.yaml")],
                   check=True, env=env, cwd=REPO)
    assert (tmp / "results" / "error_examples_mobilenetv2.png").exists()
    # synthetic Saudi pilot: 6 classes x 12 photos, 4 boxes each, 9 sites
    sroot = tmp / "saudi"; (sroot / "images").mkdir(parents=True); (sroot / "labels").mkdir()
    (sroot / "classes_name.yaml").write_text("names:\n" + "".join(f"  {i}: c{i}\n" for i in range(6)))
    grp = []
    for k in range(72):
        cls = k % 6
        img = (rng.random((120, 120, 3)) * 50 + np.array([cls * 40, 60, 200 - cls * 30])).clip(0, 255).astype("uint8")
        Image.fromarray(img).save(sroot / "images" / f"s{k:03d}.jpg")
        (sroot / "labels" / f"s{k:03d}.txt").write_text("".join(f"{cls} {0.2 + 0.2 * j} 0.5 0.15 0.3\n" for j in range(4)))
        grp.append({"file": f"s{k:03d}.jpg", "craft": "x", "keep": 1, "country": "SA", "site": "", "group_id": f"site{(k // 6) % 9}_{cls}"})
    pd.DataFrame(grp).to_csv(sroot / "source_groups.csv", index=False)
    cfg2 = yaml.safe_load((tmp / "cfg.yaml").read_text())
    cfg2["saudi"].update(dataset_root=str(sroot), results_dir=str(tmp / "saudi_out"), min_crops_per_class=30, min_groups_per_class=8)
    (tmp / "cfg2.yaml").write_text(yaml.safe_dump(cfg2))
    print("--- saudi_pilot")
    subprocess.run([sys.executable, "-m", "turath.saudi_pilot", "--config", str(tmp / "cfg2.yaml"), "--no-deep"],
                   check=True, env=env, cwd=REPO)
    assert (tmp / "saudi_out" / "pilot_results.csv").exists()
    # scarce Saudi set (like the real one): 19 Sadu photos / 14 sites, 5 Al-Qatt photos / 3 sites
    sroot2 = tmp / "saudi2"; (sroot2 / "images").mkdir(parents=True); (sroot2 / "labels").mkdir()
    names6 = ["qatt_triangles", "qatt_rhombus", "qatt_parallel_lines", "qatt_niches", "sadu_tree", "sadu_geometric_band"]
    (sroot2 / "classes_name.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names6)))
    grp = []
    for k in range(24):
        sadu = k < 19
        cls_list = [4, 5] if sadu else [0, 1, 2, 3]
        img = (rng.random((120, 120, 3)) * 50 + (np.array([200, 40, 30]) if sadu else np.array([30, 120, 200]))).clip(0, 255).astype("uint8")
        Image.fromarray(img).save(sroot2 / "images" / f"p{k:02d}.jpg")
        (sroot2 / "labels" / f"p{k:02d}.txt").write_text("".join(f"{cls_list[j % len(cls_list)]} {0.2 + 0.2 * j} 0.5 0.15 0.3\n" for j in range(1)))
        grp.append({"file": f"p{k:02d}.jpg", "group_id": f"s{k % 14}" if sadu else f"q{k % 3}"})
    pd.DataFrame(grp).to_csv(sroot2 / "source_groups.csv", index=False)
    cfg3 = yaml.safe_load((tmp / "cfg2.yaml").read_text())
    cfg3["saudi"].update(dataset_root=str(sroot2), results_dir=str(tmp / "saudi_out2"))
    (tmp / "cfg3.yaml").write_text(yaml.safe_dump(cfg3))
    print("--- saudi_pilot (scarce data)")
    subprocess.run([sys.executable, "-m", "turath.saudi_pilot", "--config", str(tmp / "cfg3.yaml"), "--no-deep"],
                   check=True, env=env, cwd=REPO)
    mode = __import__("json").load(open(tmp / "saudi_out2" / "pilot_mode.json"))["mode"]
    print("scarce mode:", mode)
    assert mode == "descriptive" and (tmp / "saudi_out2" / "feasibility_nn.csv").exists()
    assert (tmp / "saudi_out2" / "embedding_pca.png").exists()
    # real S8 counts (11 Dec): 15 photos; Al-Qatt 44 crops in 3 sites, Sadu 43 crops in 10 photos
    sroot3 = tmp / "saudi3"; (sroot3 / "images").mkdir(parents=True); (sroot3 / "labels").mkdir()
    (sroot3 / "classes_name.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names6)))
    grp = []
    plan = [(0, 15), (1, 9), (2, 16), (3, 4)]  # Al-Qatt classes and crops over 5 photos
    qbox = {k: [] for k in range(5)}
    for cls, n in plan:
        for j in range(n):
            qbox[j % 5].append(cls)
    sbox = {k: [] for k in range(10)}
    for j in range(6): sbox[j % 10].append(4)
    for j in range(37): sbox[j % 10].append(5)
    for k in range(15):
        sadu = k >= 5
        boxes = sbox[k - 5] if sadu else qbox[k]
        img = (rng.random((160, 160, 3)) * 50 + (np.array([200, 40, 30]) if sadu else np.array([30, 120, 200]))).clip(0, 255).astype("uint8")
        Image.fromarray(img).save(sroot3 / "images" / f"r{k:02d}.jpg")
        (sroot3 / "labels" / f"r{k:02d}.txt").write_text("".join(
            f"{c} {0.1 + 0.08 * (j % 10)} {0.2 + 0.3 * (j // 10)} 0.07 0.2\n" for j, c in enumerate(boxes)))
        grp.append({"file": f"r{k:02d}.jpg", "group_id": f"s{k}" if sadu else f"q{min(k, 2)}"})
    pd.DataFrame(grp).to_csv(sroot3 / "source_groups.csv", index=False)
    cfg4 = yaml.safe_load((tmp / "cfg2.yaml").read_text())
    cfg4["saudi"].update(dataset_root=str(sroot3), results_dir=str(tmp / "saudi_out3"))
    (tmp / "cfg4.yaml").write_text(yaml.safe_dump(cfg4))
    print("--- saudi_pilot (real S8 counts)")
    subprocess.run([sys.executable, "-m", "turath.saudi_pilot", "--config", str(tmp / "cfg4.yaml"), "--no-deep"],
                   check=True, env=env, cwd=REPO)
    m4 = __import__("json").load(open(tmp / "saudi_out3" / "pilot_mode.json"))
    print("S8-like mode:", m4["mode"], m4["crafts"], "passing", m4["classes_passing"])
    best = pd.read_csv(tmp / "results" / "cv_best_per_model.csv")
    assert len(best) == 11, best
    assert (tmp / "results" / "cost_table.csv").exists()
    print("SMOKE TEST PASSED")
