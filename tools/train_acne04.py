#!/usr/bin/env python3
"""Prepare ACNE04 fold-0 YOLO data, train a small lesion detector, validate and export ONNX.

The source dataset is downloaded at runtime from Hugging Face. Original images are
kept only in the ephemeral runner and are NOT included in the release artifact.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from datasets import load_dataset
from PIL import Image
from ultralytics import YOLO

ROOT = Path("work/acne04")
DATA = ROOT / "yolo"
OUT = Path("runs/acne04")
IMGSZ = 640
EPOCHS = 30


def boxes_for(row):
    boxes = row["lesion_boxes"] or {}
    xs1, ys1 = boxes.get("xmin", []), boxes.get("ymin", [])
    xs2, ys2 = boxes.get("xmax", []), boxes.get("ymax", [])
    if not (len(xs1) == len(ys1) == len(xs2) == len(ys2)):
        raise ValueError(f"Malformed lesion_boxes for {row['file_name']}")
    return zip(xs1, ys1, xs2, ys2)


def main():
    if ROOT.exists():
        shutil.rmtree(ROOT)
    for split in ("train", "val"):
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)

    ds = load_dataset("Layered-Labs/ACNE04", split="train")
    train_rows = [r for r in ds if r["fold_0_split"] == "train"]
    val_rows = [r for r in ds if r["fold_0_split"] == "test"]
    if len(train_rows) != 1165 or len(val_rows) != 292:
        raise RuntimeError(f"Unexpected fold-0 split: train={len(train_rows)} val={len(val_rows)}")

    counts = {"train_images": 0, "val_images": 0, "train_boxes": 0, "val_boxes": 0}

    def write_rows(rows, split):
        for index, row in enumerate(rows):
            image = row["image"]
            if not isinstance(image, Image.Image):
                raise TypeError(f"Expected decoded PIL image, got {type(image)!r}")
            image = image.convert("RGB")
            width, height = image.size
            stem = Path(row["file_name"]).stem
            image.save(DATA / "images" / split / f"{stem}.jpg", quality=95)
            label_path = DATA / "labels" / split / f"{stem}.txt"
            n = 0
            with label_path.open("w", encoding="utf-8") as f:
                for x1, y1, x2, y2 in boxes_for(row):
                    x1, x2 = max(0, min(float(x1), width)), max(0, min(float(x2), width))
                    y1, y2 = max(0, min(float(y1), height)), max(0, min(float(y2), height))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                    bw, bh = (x2 - x1) / width, (y2 - y1) / height
                    f.write(f"0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n")
                    n += 1
            counts[f"{split}_images"] += 1
            counts[f"{split}_boxes"] += n

    write_rows(train_rows, "train")
    write_rows(val_rows, "val")
    if counts["train_boxes"] < 10000 or counts["val_boxes"] < 1000:
        raise RuntimeError(f"Annotation count sanity check failed: {counts}")

    yaml = DATA / "acne04.yaml"
    yaml.write_text(
        f"path: {DATA.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: acne_lesion\n",
        encoding="utf-8",
    )

    model = YOLO("yolo11n.pt")
    result = model.train(
        data=str(yaml), imgsz=IMGSZ, epochs=EPOCHS, batch=8, device="cpu",
        workers=2, patience=8, cache=False, amp=False, seed=42, deterministic=True,
        project=str(OUT), name="yolo11n_fold0", exist_ok=True,
        plots=True, save=True, verbose=True,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training did not produce {best}")

    trained = YOLO(str(best))
    metrics = trained.val(data=str(yaml), imgsz=IMGSZ, device="cpu", plots=True)
    export_path = trained.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=False, dynamic=False)
    export_path = Path(export_path)
    if not export_path.is_file():
        raise FileNotFoundError(f"ONNX export missing: {export_path}")

    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, OUT / "acne04_yolo11n_best.pt")
    shutil.copy2(export_path, OUT / "acne04_yolo11n.onnx")
    report = {
        "dataset": "Layered-Labs/ACNE04",
        "split": "fold_0_split",
        "counts": counts,
        "epochs_requested": EPOCHS,
        "image_size": IMGSZ,
        "model": "Ultralytics YOLO11n pretrained transfer learning",
        "metrics": {
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
        "note": "Research-only evaluation; not a medical diagnostic model. Metrics are on fold-0 test split.",
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "DATASET_ATTRIBUTION.txt").write_text(
        "Dataset: ACNE04, Layered-Labs/ACNE04 (repackaging of original ACNE04).\n"
        "Original work: Wu et al., Joint Acne Image Grading and Counting via Label Distribution Learning, ICCV 2019.\n"
        "Dataset license: acne04-academic-use-only. Use and redistribution subject to the original authors' permission.\n"
        "Dataset page: https://huggingface.co/datasets/Layered-Labs/ACNE04\n"
        "This artifact contains trained weights and metrics only; source photographs are not included.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
