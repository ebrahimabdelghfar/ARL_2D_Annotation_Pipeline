"""Train/val split of an exported dataset (output/<version>/), written beside it, never into it.

Whole scenes are held out for val: frames of one scene are near-duplicates, so a random split
would leak. <out>/ gets
  images -> <dataset>/images                                  one symlink
  labels/<scene>/<group> -> <dataset>/<labels|labels_det>/... per-folder symlinks, so the trainers'
                                                              .cache files land in <out>, not the dataset
  train.txt, val.txt, data.yaml                               what Ultralytics / YOLOv5 --data read

  python examples/prepare.py output/v1.0-yolo                 # prints <out>/data.yaml
  python examples/prepare.py output/v1.0-yolo --task segment --val-scenes session_a session_b
"""
from __future__ import annotations

import argparse
import os

import yaml

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def link(target: str, path: str) -> None:
    if os.path.islink(path) and os.readlink(path) != target:
        os.unlink(path)
    if not os.path.lexists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.symlink(target, path)


def prepare(dataset: str, out: str | None = None, task: str = "detect",
            val_scenes: list[str] | None = None, limit: int = 0) -> str:
    """Write the split for `task` ('detect' reads labels_det/, 'segment' labels/); return data.yaml."""
    dataset = os.path.abspath(dataset)
    out = os.path.abspath(out or os.path.join(os.path.dirname(dataset), "train",
                                              f"{os.path.basename(dataset)}-{task}"))
    if os.path.commonpath([dataset, out]) == dataset:
        raise SystemExit(f"--out {out} is inside the dataset; it must sit beside it")
    names = yaml.safe_load(open(os.path.join(dataset, "data.yaml")))["names"]
    scenes = sorted(d for d in os.listdir(os.path.join(dataset, "images"))
                    if os.path.isdir(os.path.join(dataset, "images", d)))
    val_scenes = val_scenes or scenes[-1:]
    if unknown := set(val_scenes) - set(scenes):
        raise SystemExit(f"unknown --val-scenes {sorted(unknown)}; scenes: {scenes}")

    link(os.path.join(dataset, "images"), os.path.join(out, "images"))
    labels = os.path.join(dataset, "labels_det" if task == "detect" else "labels")
    for d, _, files in os.walk(labels):
        if any(f.endswith(".txt") for f in files):
            link(d, os.path.join(out, "labels", os.path.relpath(d, labels)))

    split = {"train": [], "val": []}
    for scene in scenes:
        for d, _, files in os.walk(os.path.join(dataset, "images", scene)):
            rel = os.path.relpath(d, os.path.join(dataset, "images"))
            split["val" if scene in val_scenes else "train"] += sorted(
                os.path.join(out, "images", rel, f) for f in files if f.lower().endswith(IMAGE_EXTS))
    for k, paths in split.items():
        if limit and len(paths) > limit:  # evenly spaced, so a smoke run still sees every scene
            paths = [paths[i * len(paths) // limit] for i in range(limit)]
        if not paths:
            raise SystemExit(f"{k} split is empty (val scenes: {val_scenes})")
        with open(os.path.join(out, f"{k}.txt"), "w") as f:
            f.write("\n".join(paths) + "\n")
        print(f"{k:5s} {len(paths):6d} images  {'val scenes: ' + ' '.join(val_scenes) if k == 'val' else ''}")

    data = os.path.join(out, "data.yaml")
    with open(data, "w") as f:
        yaml.safe_dump({"path": out, "train": "train.txt", "val": "val.txt", "names": names}, f,
                       sort_keys=False)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", default="output/v1.0-yolo", help="exported dataset dir")
    ap.add_argument("--out", help="default: output/train/<version>-<task>")
    ap.add_argument("--task", choices=["detect", "segment"], default="detect")
    ap.add_argument("--val-scenes", nargs="+", help="scenes held out for val (default: last by name)")
    ap.add_argument("--limit", type=int, default=0, help="cap each split at n images (smoke runs)")
    a = ap.parse_args()
    print(prepare(a.dataset, a.out, a.task, a.val_scenes, a.limit))


if __name__ == "__main__":
    main()
