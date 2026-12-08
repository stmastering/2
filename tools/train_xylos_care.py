#!/usr/bin/env python3
"""Train a YOLO11 instance-segmentation model on Roboflow Xylos Care v2.

The Roboflow API key is read only from ROBOFLOW_API_KEY. Dataset images are
kept on the ephemeral runner and are not uploaded as workflow artifacts.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

OUT = Path("runs/xylos-care")
EPOCHS = int(os.getenv("XYLOS_EPOCHS", "40"))
IMGSZ = int(os.getenv("XYLOS_IMGSZ", "640"))
BATCH = int(os.getenv("XYLOS_BATCH", "8"))
VERSION = 2


def main() -> None:
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GitHub Actions secret ROBOFLOW_API_KEY. "
            "Add it in Settings > Secrets and variables > Actions."
        )

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace("learnml-qi2uu").project("xylos-care-ydx60")
    dataset = project.version(VERSION).download("yolov8")
    data_yaml = Path(dataset.location) / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Roboflow export did not contain {data_yaml}")

    # Check that this export actually contains polygon segmentation labels.
    label_files = list(Path(dataset.location).glob("**/labels/*.txt"))
    if not label_files:
        raise RuntimeError("No YOLO label files found in the Roboflow export.")
    polygon_rows = 0
    for label_file in label_files[:100]:
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                polygon_rows += 1
    if polygon_rows == 0:
        raise RuntimeError(
            "Export labels do not look like YOLO segmentation polygons; "
            "refusing to train a segmentation model on detection boxes."
        )

    model = YOLO("yolo11n-seg.pt")
    result = model.train(
        data=str(data_yaml),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        device="cpu",
        workers=2,
        patience=10,
        cache=False,
        amp=False,
        seed=42,
        deterministic=True,
        project=str(OUT),
        name="yolo11n_seg_v2",
        exist_ok=True,
        plots=True,
        save=True,
        verbose=True,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training did not produce {best}")

    trained = YOLO(str(best))
    metrics = trained.val(data=str(data_yaml), imgsz=IMGSZ, device="cpu", plots=True)
    export_path = Path(trained.export(
        format="onnx", imgsz=IMGSZ, opset=17, simplify=False, dynamic=False
    ))
    if not export_path.is_file():
        raise FileNotFoundError(f"ONNX export missing: {export_path}")

    shutil.copy2(best, OUT / "xylos_care_yolo11n_seg_best.pt")
    shutil.copy2(export_path, OUT / "xylos_care_yolo11n_seg.onnx")

    names = trained.names
    report = {
        "dataset": "learnml-qi2uu/xylos-care-ydx60",
        "dataset_version": VERSION,
        "dataset_license": "CC BY 4.0",
        "task": "instance_segmentation",
        "model": "Ultralytics YOLO11n-seg transfer learning",
        "epochs_requested": EPOCHS,
        "image_size": IMGSZ,
        "batch": BATCH,
        "classes": names,
        "metrics": {
            "mask_map50": float(metrics.seg.map50),
            "mask_map50_95": float(metrics.seg.map),
            "box_map50": float(metrics.box.map50),
            "box_map50_95": float(metrics.box.map),
        },
        "note": (
            "Research retouching model, not a medical diagnostic model. "
            "Dataset images are not included in this artifact."
        ),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "DATASET_ATTRIBUTION.txt").write_text(
        "Dataset: xylos care, by learnml, Roboflow Universe.\n"
        "Project: https://universe.roboflow.com/learnml-qi2uu/xylos-care-ydx60\n"
        "Version: 2. License stated on project page: CC BY 4.0.\n"
        "Please retain attribution to learnml and verify the license on the exact "
        "downloaded version before redistributing weights or derivatives.\n"
        "Dataset photographs are not included in this artifact.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
