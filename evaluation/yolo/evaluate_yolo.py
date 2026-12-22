"""Evaluate the existing YOLOv8n checkpoint (models/best.pt) without retraining.

Extracts ``whitefly_dataset/`` from the preserved YOLO backup ZIP into
``existing_work/YOLO/extracted/whitefly_dataset/`` if not already present,
runs Ultralytics CPU validation on ``test/images`` (matching the training
``data.yaml`` validation split), compares against Colab Epoch-50 metrics, and
writes observed results to ``evaluation/yolo/yolo_metrics.json`` and
``evaluation/yolo/yolo_metrics.csv``.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

YOLO_ZIP = PROJECT_ROOT / "existing_work" / "YOLO" / "zip_backup" / "project_backup(YOLOv8n).zip"
EXTRACTED_DATASET_DIR = PROJECT_ROOT / "existing_work" / "YOLO" / "extracted" / "whitefly_dataset"
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
EVAL_DIR = PROJECT_ROOT / "evaluation" / "yolo"


def ensure_dataset_extracted() -> Path:
    """Extract ``whitefly_dataset/`` read-only from backup ZIP if not yet extracted."""
    marker = EXTRACTED_DATASET_DIR / "test" / "images"
    if marker.exists() and any(marker.iterdir()):
        print(f"[skip] Dataset already extracted at {EXTRACTED_DATASET_DIR}")
        return EXTRACTED_DATASET_DIR

    extract_root = EXTRACTED_DATASET_DIR.parent
    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"Extracting whitefly_dataset/ from {YOLO_ZIP} -> {extract_root} ...")
    with zipfile.ZipFile(YOLO_ZIP, "r") as zf:
        members = [m for m in zf.namelist() if m.startswith("whitefly_dataset/")]
        for member in members:
            zf.extract(member, path=extract_root)
    print(f"Extracted {len(members)} entries.")
    return EXTRACTED_DATASET_DIR


def write_eval_yaml(dataset_dir: Path) -> Path:
    """Write local data YAML preserving the 1-class ``whitefly`` configuration."""
    eval_yaml = EVAL_DIR / "data_eval.yaml"
    content = (
        f"path: {dataset_dir.as_posix()}\n\n"
        "train: train/images\n"
        "val: test/images\n"
        "test: test/images\n\n"
        "nc: 1\n"
        "names:\n"
        "  0: whitefly\n"
    )
    eval_yaml.write_text(content, encoding="utf-8")
    return eval_yaml


def read_colab_epoch50_metrics() -> dict[str, float]:
    """Read final Epoch-50 validation metrics from the original Colab results.csv."""
    with zipfile.ZipFile(YOLO_ZIP, "r") as zf:
        raw = zf.read("runs/whitefly/yolov8n-2/results.csv").decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    last = rows[-1]
    return {
        "epoch": int(float(last["epoch"])),
        "precision": float(last["metrics/precision(B)"]),
        "recall": float(last["metrics/recall(B)"]),
        "mAP50": float(last["metrics/mAP50(B)"]),
        "mAP50_95": float(last["metrics/mAP50-95(B)"]),
    }


def main() -> int:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO checkpoint not found: {MODEL_PATH}")
    if not YOLO_ZIP.exists():
        raise FileNotFoundError(f"YOLO backup ZIP not found: {YOLO_ZIP}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dir = ensure_dataset_extracted()
    eval_yaml = write_eval_yaml(dataset_dir)

    test_images_count = len(list((dataset_dir / "test" / "images").glob("*")))
    train_images_count = len(list((dataset_dir / "train" / "images").glob("*")))

    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    print("Running Ultralytics CPU validation on whitefly_dataset/test/images ...")
    val_results = model.val(
        data=str(eval_yaml),
        split="val",
        imgsz=640,
        device="cpu",
        plots=True,
        save_json=False,
        project=str(EVAL_DIR),
        name="val_run",
        exist_ok=True,
        verbose=False,
    )

    box = val_results.box
    local_metrics = {
        "precision": round(float(box.mp), 5),
        "recall": round(float(box.mr), 5),
        "mAP50": round(float(box.map50), 5),
        "mAP50_95": round(float(box.map), 5),
        "fitness": round(float(val_results.fitness), 5),
    }
    speed_ms = {k: round(float(v), 3) for k, v in val_results.speed.items()}
    colab_metrics = read_colab_epoch50_metrics()

    summary = {
        "model_path": str(MODEL_PATH),
        "classes": {int(k): str(v) for k, v in model.names.items()},
        "device": "cpu",
        "imgsz": 640,
        "dataset_train_images": train_images_count,
        "dataset_val_test_images": test_images_count,
        "split_caveat": (
            "Original whitefly_dataset/data.yaml sets val=test/images and test=test/images "
            "(142 images); there is no independent held-out validation split."
        ),
        "local_validation_metrics": local_metrics,
        "speed_ms_per_image": speed_ms,
        "colab_epoch50_reference": colab_metrics,
    }

    json_path = EVAL_DIR / "yolo_metrics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = EVAL_DIR / "yolo_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_source",
                "device",
                "split",
                "images_evaluated",
                "precision",
                "recall",
                "mAP50",
                "mAP50_95",
                "inference_ms_per_image",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "run_source": "local_best_pt_val",
                "device": "cpu",
                "split": "test/images",
                "images_evaluated": test_images_count,
                "precision": local_metrics["precision"],
                "recall": local_metrics["recall"],
                "mAP50": local_metrics["mAP50"],
                "mAP50_95": local_metrics["mAP50_95"],
                "inference_ms_per_image": speed_ms.get("inference"),
            }
        )
        writer.writerow(
            {
                "run_source": "colab_epoch50_results_csv",
                "device": "Tesla T4 (Colab)",
                "split": "test/images",
                "images_evaluated": test_images_count,
                "precision": colab_metrics["precision"],
                "recall": colab_metrics["recall"],
                "mAP50": colab_metrics["mAP50"],
                "mAP50_95": colab_metrics["mAP50_95"],
                "inference_ms_per_image": "",
            }
        )

    print("YOLO evaluation saved:")
    print(f"  - {json_path}")
    print(f"  - {csv_path}")
    print("Measured local metrics:", local_metrics)
    print("Speed (ms/image):", speed_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
