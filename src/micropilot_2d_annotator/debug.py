"""`make debug` — draw the exported YOLO labels back onto their images, and count them.

Reads the dataset as a trainer would (labels/ polygons, labels_det/ boxes, data.yaml names), so
what you see is what was written, not what the model returned. Output mirrors the 3D pipeline:
  <out>/_debug/<scene>/<group>/<name>.jpg   filled mask + outline, box, class name
  <out>/_debug/<scene>/index.jpg            grid of those renders
and prints per-scene, per-class counts.
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import Counter

import cv2
import numpy as np
import yaml


# BGR, distinct at a glance (tab10 reordered so no two early entries are near hues, + 2); assigned in order to the class ids the dataset uses, so
# neighbouring ids like car (2) and truck (7) never land on similar hues
PALETTE = [(180, 119, 31), (14, 127, 255), (44, 160, 44), (40, 39, 214), (189, 103, 148),
           (0, 230, 255), (194, 119, 227), (207, 190, 23), (34, 189, 188), (255, 0, 255),
           (127, 127, 127), (75, 86, 140)]


def palette(ids) -> dict[int, tuple[int, int, int]]:
    return {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(sorted(ids))}


def _read(path: str) -> list[list[float]]:
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [[float(v) for v in l.split()] for l in f if l.strip()]


def render(img: np.ndarray, seg: list, det: list, names: dict, colors: dict) -> np.ndarray:
    h, w = img.shape[:2]
    fill = img.copy()
    for row in seg:
        xy = np.round(np.array(row[1:]).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(fill, [xy], colors[int(row[0])])
    out = cv2.addWeighted(fill, 0.4, img, 0.6, 0)
    for row in seg:
        xy = np.round(np.array(row[1:]).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.polylines(out, [xy], True, colors[int(row[0])], 1)
    for cid, cx, cy, bw, bh in det:
        c = colors[int(cid)]
        x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        cv2.rectangle(out, (x0, y0), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), c, 2)
        label = names.get(int(cid), str(int(cid)))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y0, th + 4)
        cv2.rectangle(out, (x0, ty - th - 4), (x0 + tw + 4, ty), c, -1)
        ink = (0, 0, 0) if 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2] > 140 else (255, 255, 255)
        cv2.putText(out, label, (x0 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1)
    return out


def contact_sheet(tiles: list[np.ndarray], cols: int = 6, width: int = 360) -> np.ndarray:
    tiles = [cv2.resize(t, (width, int(t.shape[0] * width / t.shape[1]))) for t in tiles]
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def run(out: str, version: str, scenes: list[str], per_group: int) -> None:
    root = os.path.join(out, version)
    with open(os.path.join(root, "data.yaml")) as f:
        names = yaml.safe_load(f)["names"]
    scenes = scenes or sorted(os.listdir(os.path.join(root, "labels")))
    used = {int(r[0]) for p in glob.glob(os.path.join(root, "labels", "**", "*.txt"), recursive=True)
            for r in _read(p)}
    colors = palette(used)
    total, total_imgs, total_empty = Counter(), 0, 0
    for scene in scenes:
        labels = sorted(glob.glob(os.path.join(root, "labels", glob.escape(scene), "**", "*.txt"),
                                  recursive=True))
        if not labels:
            raise SystemExit(f"ERROR: no labels for scene '{scene}' in {root}")
        counts, empty = Counter(), 0
        groups: dict[str, list[str]] = {}
        for p in labels:
            rows = _read(p)
            counts.update(int(r[0]) for r in rows)
            empty += not rows
            groups.setdefault(os.path.dirname(p), []).append(p)

        tiles = []
        for paths in groups.values():
            # evenly spaced over the group, so a session's start, middle and end all show
            pick = paths if per_group <= 0 else [paths[i] for i in
                                                  np.linspace(0, len(paths) - 1, min(per_group, len(paths))).astype(int)]
            for p in pick:
                rel = os.path.relpath(p, os.path.join(root, "labels"))
                stem = os.path.splitext(rel)[0]
                img_path = next(iter(glob.glob(glob.escape(os.path.join(root, "images", stem)) + ".*")), None)
                if img_path is None:
                    continue
                img = render(cv2.imread(img_path), _read(p),
                             _read(os.path.join(root, "labels_det", rel)), names, colors)
                cv2.putText(img, os.path.relpath(img_path, os.path.join(root, "images")), (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                dst = os.path.join(out, "_debug", stem + ".jpg")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                tiles.append(img)
        sheet = os.path.join(out, "_debug", scene, "index.jpg")
        if tiles:
            cv2.imwrite(sheet, contact_sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])

        print(f"\n{scene}: {len(labels)} images ({empty} with no objects), "
              f"{sum(counts.values())} objects, {len(tiles)} renders -> {os.path.dirname(sheet)}/")
        for cid, n in counts.most_common():
            print(f"  {cid:>3} {names.get(cid, '?'):<16} {n:>6}")
        total.update(counts)
        total_imgs, total_empty = total_imgs + len(labels), total_empty + empty

    print(f"\nTOTAL: {len(scenes)} scenes, {total_imgs} images ({total_empty} with no objects), "
          f"{sum(total.values())} objects")
    for cid, n in total.most_common():
        print(f"  {cid:>3} {names.get(cid, '?'):<16} {n:>6}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="output")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--scene", action="append", default=[], help="scene name (repeatable); default all")
    ap.add_argument("--per-group", type=int, default=12, help="renders per camera/subfolder (0 = all)")
    a = ap.parse_args()
    with open(a.config) as f:
        version = yaml.safe_load(f).get("export", {}).get("version", "v1.0-yolo")
    run(a.out, version, a.scene, a.per_group)


if __name__ == "__main__":
    main()
