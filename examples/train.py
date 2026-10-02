"""Train an Ultralytics YOLO model on an exported dataset (output/<version>/).

The model decides the task: a `-seg` model trains on the masks (labels/), any other on the boxes
(labels_det/). Runs land in output/runs/<task>/<name>/; downloaded weights in checkpoints/.

  python examples/train.py                                          # yolo26n, boxes, 50 epochs
  python examples/train.py --model yolo11s-seg.pt --epochs 100      # masks
  python examples/train.py --model yolov5su.pt                      # YOLOv5 architecture, Ultralytics trainer
  python examples/train.py --epochs 1 --limit 200                   # smoke run
"""
from __future__ import annotations

import argparse
import os

# Ultralytics pip-installs what its checks find missing; its opencv-python would pull numpy 2 over SAM3's pin
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO  # noqa: E402

from prepare import prepare

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", default=os.path.join(ROOT, "output", "v1.0-yolo"))
    ap.add_argument("--model", default="yolo26n.pt", help="Ultralytics weights or model .yaml")
    ap.add_argument("--val-scenes", nargs="+", help="scenes held out for val (default: last by name)")
    ap.add_argument("--limit", type=int, default=0, help="cap each split at n images (smoke runs)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="train")
    a = ap.parse_args()

    dataset = os.path.abspath(a.dataset)
    model_path = os.path.abspath(a.model) if os.path.exists(a.model) else a.model
    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    os.chdir(os.path.join(ROOT, "checkpoints"))  # Ultralytics downloads weights (and its AMP-check model) to cwd

    model = YOLO(model_path)
    data = prepare(dataset, task=model.task, val_scenes=a.val_scenes, limit=a.limit)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=os.path.join(ROOT, "output", "runs", model.task), name=a.name)
    print(f"best weights: {model.trainer.best}")


if __name__ == "__main__":
    main()
