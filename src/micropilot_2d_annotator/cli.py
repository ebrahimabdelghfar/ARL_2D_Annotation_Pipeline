"""2D annotation: SAM3.1 text-prompted segmentation of camera images -> YOLO labels.

Each input is detected as one of:
  * a session      (<dir>/cameras/<cam>_camera_raw/*.jpg)  -> one group per camera
  * a folder of sessions                                   -> each session, as above
  * a folder of images (searched recursively)              -> one group per subfolder

No LiDAR, no sync: every image is labelled on its own, so the SAM3 IMAGE model is used, not the
video tracker the 3D pipeline needs for track ids. The backbone runs once per image and each
prompt only re-runs the grounding head.

Output: one dataset per version, like the 3D export's <out>/<version>/. Every input is a scene
merged into it; other scenes are kept, and a re-run of a scene resumes it:
  <out>/<version>/images/<scene>/<group>/<name>.<ext>
  <out>/<version>/labels/<scene>/<group>/<name>.txt      YOLO-seg: id x1 y1 x2 y2 ...  (polygon)
  <out>/<version>/labels_det/<scene>/<group>/<name>.txt  YOLO-det: id cx cy w h        (full mask)
  <out>/<version>/data.yaml
  <out>/<version>/scenes.json                            scene -> source, counts, last update
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import shutil
import time

import numpy as np
import yaml

# Ultralytics COCO-80 names, index = YOLO class id.
COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def load_prompts(path: str) -> tuple[list[dict], list[str]]:
    """-> (enabled prompt rows, data.yaml names indexed by class id). Bad ids/names abort."""
    with open(path) as f:
        rows = yaml.safe_load(f)["classes"]
    extra: dict[int, str] = {}
    for r in rows:
        if r.get("suppress"):  # no class: its masks only remove detections, see suppress()
            continue
        cid, name = int(r["coco_id"]), r["name"]
        if cid < len(COCO80):
            if COCO80[cid] != name:
                raise SystemExit(f"{path}: coco_id {cid} is '{COCO80[cid]}', not '{name}'")
        elif extra.setdefault(cid, name) != name:
            raise SystemExit(f"{path}: coco_id {cid} named both '{extra[cid]}' and '{name}'")
    if sorted(extra) != list(range(len(COCO80), len(COCO80) + len(extra))):
        raise SystemExit(f"{path}: extension ids must be contiguous from 80, got {sorted(extra)}")
    names = COCO80 + [extra[k] for k in sorted(extra)]
    return [r for r in rows if r.get("enabled", True)], names


def _stamp_key(path: str) -> tuple[int, int]:
    # `<sec>_<ns>` with an UNPADDED ns field, so lexicographic order is wrong
    sec, ns = os.path.splitext(os.path.basename(path))[0].split("_")
    return int(sec), int(ns)


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def is_session(d: str) -> bool:
    return bool(glob.glob(os.path.join(d, "cameras", "*_camera_raw")))


def expand_inputs(paths: list[str]) -> list[str]:
    """A folder of sessions becomes its sessions; a session or an image folder stays as it is."""
    out = []
    for p in paths:
        if not os.path.isdir(p):
            raise SystemExit(f"ERROR: {p} is not a directory")
        subs = sorted(d for d in glob.glob(os.path.join(p, "*")) if os.path.isdir(d) and is_session(d))
        out += subs if subs and not is_session(p) else [p]
    return out


def list_images(src: str, cams: list[str], stride: int) -> list[tuple[str, str]]:
    """-> [(group, image_path)], each group in order, every `stride`-th image."""
    out = []
    if is_session(src):
        for cam in cams:
            paths = sorted(glob.glob(os.path.join(src, "cameras", f"{cam}_camera_raw", "*.jpg")),
                           key=_stamp_key)
            if not paths:
                raise SystemExit(f"ERROR: no images for camera '{cam}' in {src}")
            out += [(cam, p) for p in paths[::stride]]
        return out
    for root, dirs, files in os.walk(src):
        dirs.sort()
        imgs = sorted(f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXT)
        stems = [os.path.splitext(f)[0] for f in imgs]
        if len(set(stems)) != len(stems):  # a.jpg + a.png would share one label file
            raise SystemExit(f"ERROR: {root} has images differing only by extension")
        rel = os.path.relpath(root, src)
        # flattened: a nested `images/` dir would break Ultralytics' images->labels path swap
        group = "" if rel == "." else rel.replace(os.sep, "__")
        out += [(group, os.path.join(root, f)) for f in imgs[::stride]]
    if not out:
        raise SystemExit(f"ERROR: {src} is neither a session nor a folder with images")
    return out


def scene_name(index: dict, src: str) -> str:
    """The folder name; `_2`, `_3`... when another source already holds that name."""
    src = os.path.abspath(src)
    base = name = os.path.basename(os.path.normpath(src))
    k = 1
    while name in index and index[name]["source"] != src:
        k += 1
        name = f"{base}_{k}"
    return name


def drop_specks(mask: np.ndarray, min_frac: float) -> np.ndarray:
    """Drop connected components smaller than `min_frac` of the largest (3D stage1/masks.py)."""
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    if n < 2:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return np.isin(lab, [i + 1 for i in range(n) if sizes[i] >= min_frac * sizes.max()])


def mask_polygon(mask: np.ndarray, eps_px: float) -> np.ndarray:
    """One polygon [N,2] (x, y px) per mask. Split parts (occluded by a pole) are joined by
    zero-width bridges at their closest points, as a YOLO-seg line holds one polygon. Holes are
    dropped: the format cannot express them."""
    import cv2

    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = [cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2) for c in cs]
    parts = sorted((p for p in parts if len(p) >= 3), key=len, reverse=True)
    if not parts:
        return np.zeros((0, 2))
    poly = parts[0]
    for c in parts[1:]:
        d = ((poly[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(d.argmin(), d.shape)
        c = np.roll(c, -j, axis=0)
        poly = np.concatenate([poly[: i + 1], c, c[:1], poly[i:]])
    return poly


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    return float(inter / (np.logical_or(a, b).sum() or 1))


def dedup(dets: list[dict], iou: float, nest: float) -> list[dict]:
    """1. Across all prompts: highest score wins an object; lower-scored overlaps are dropped.
    2. Same class, nested (>= `nest` of the smaller mask inside the bigger): SAM3 returns a row
       of barrier units both as one group mask and as each unit, and a unit covers only ~half the
       group, so IoU never catches it. A parent that >= 2 nested dets cover to >= `nest` is that
       group -> drop it, keep the units. A single nested det is a part -> drop the part.
    """
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(mask_iou(d["mask"], k["mask"]) < iou for k in kept):
            kept.append(d)
    area = [int(d["mask"].sum()) for d in kept]
    drop: set[int] = set()
    for p in sorted(range(len(kept)), key=lambda i: -area[i]):
        if p in drop:
            continue
        kids = [c for c in range(len(kept)) if c != p and c not in drop and area[c] <= area[p]
                and kept[c]["id"] == kept[p]["id"]
                and np.logical_and(kept[c]["mask"], kept[p]["mask"]).sum() >= nest * area[c]]
        if not kids:
            continue
        union = np.logical_or.reduce([kept[c]["mask"] for c in kids])
        if len(kids) >= 2 and np.logical_and(union, kept[p]["mask"]).sum() >= nest * area[p]:
            drop.add(p)
        else:
            drop.update(kids)
    return [d for i, d in enumerate(kept) if i not in drop]


def suppress(dets: list[dict], walls: list[np.ndarray], nest: float) -> list[dict]:
    """Drop detections lying >= `nest` inside a `suppress: true` prompt's mask. For objects that
    are really pictures: SAM3 correctly finds the armoured trucks and cars PAINTED on a mural, but
    their masks are parts of the wall, so IoU against a whole-wall mask never matches them."""
    return [d for d in dets if not any(np.logical_and(d["mask"], w).sum() >= nest * d["mask"].sum()
                                       for w in walls)]


def yolo_lines(dets: list[dict], hw: tuple[int, int], eps_px: float) -> tuple[list[str], list[str]]:
    """-> (seg lines, det lines), coordinates normalized to [0, 1]."""
    h, w = hw
    seg, det = [], []
    for d in dets:
        ys, xs = np.nonzero(d["mask"])
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        det.append(f"{d['id']} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                   f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        poly = mask_polygon(d["mask"], eps_px)
        if len(poly):
            xy = np.clip(poly / [w, h], 0.0, 1.0)
            seg.append(f"{d['id']} " + " ".join(f"{v:.6f}" for v in xy.reshape(-1)))
    return seg, det


def _link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:  # other filesystem
        shutil.copy2(src, dst)


def write_data_yaml(root: str, names: list[str]) -> None:
    """Refuses a class table that renumbers what earlier scenes were labelled with; appending
    new extension classes (ids past the old end) is fine."""
    path = os.path.join(root, "data.yaml")
    if os.path.isfile(path):
        with open(path) as f:
            old = yaml.safe_load(f)["names"]
        old = [old[i] for i in sorted(old)]
        if names[: len(old)] != old:
            raise SystemExit(f"ERROR: {path} was labelled with a different class table; use a new "
                             "export.version, or relabel every scene with --overwrite")
    # ponytail: val == train; split scenes into train/val dirs when a real val set is needed
    # No "path" key: Ultralytics then roots the dataset at data.yaml's own folder, so the
    # dataset keeps working after being moved to another machine.
    with open(path, "w") as f:
        yaml.safe_dump({"train": "images", "val": "images",
                        "names": dict(enumerate(names))}, f, sort_keys=False)


def load_index(root: str) -> dict:
    path = os.path.join(root, "scenes.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_index(root: str, index: dict) -> None:
    tmp = os.path.join(root, "scenes.json.tmp")
    with open(tmp, "w") as f:
        json.dump(index, f, indent=2, sort_keys=True)
    os.replace(tmp, os.path.join(root, "scenes.json"))


def scene_counts(root: str, scene: str) -> tuple[int, int]:
    """(labelled images, objects) on disk for one scene, resumed runs included."""
    n_img = n_obj = 0
    for p in glob.glob(os.path.join(root, "labels", glob.escape(scene), "**", "*.txt"), recursive=True):
        n_img += 1
        with open(p) as f:
            n_obj += sum(1 for _ in f)
    return n_img, n_obj


def run(inputs: list[str], out: str, cfg: dict, prompts: list[dict], names: list[str],
        limit: int, overwrite: bool) -> None:
    root = os.path.join(out, cfg.get("export", {}).get("version", "v1.0-yolo"))
    os.makedirs(root, exist_ok=True)
    write_data_yaml(root, names)  # before the model loads: a bad class table fails in a second
    index = load_index(root)
    stride = int(cfg.get("frame_stride", 1))
    jobs = []
    for src in expand_inputs(inputs):
        scene = scene_name(index, src)
        index.setdefault(scene, {"source": os.path.abspath(src)})
        jobs.append((scene, src, list_images(src, cfg["cameras"], stride)[: limit or None]))

    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    ckpt = cfg["sam3"]["checkpoint"]
    if not os.path.isfile(ckpt):
        raise SystemExit(f"ERROR: SAM3 checkpoint {ckpt} not found — run `make ckpt`")
    # The image model loads the `detector.*` half of the 3.1 multiplex checkpoint; it reports
    # `vision_backbone.convs.3` missing, which is the 0.5x level that scalp=1 discards unused.
    model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=min(p["min_score"] for p in prompts))
    eps = float(cfg.get("polygon_eps_px", 1.0))
    speck, dedup_iou = float(cfg.get("speck_min_frac", 0.02)), float(cfg.get("dedup_iou", 0.7))
    dedup_nest = float(cfg.get("dedup_nest", 0.8))

    for scene, src_dir, items in jobs:
        t0, n_obj = time.time(), 0
        for k, (group, src) in enumerate(items):
            stem = os.path.splitext(os.path.basename(src))[0]
            paths = {d: os.path.join(root, d, scene, group) for d in ("images", "labels", "labels_det")}
            seg_path = os.path.join(paths["labels"], stem + ".txt")
            if not overwrite and os.path.exists(seg_path):
                continue  # done by an earlier run
            try:
                img = Image.open(src).convert("RGB")
            except OSError as e:  # e.g. last frame truncated when the recorder stopped
                print(f"WARNING: skipping unreadable {src}: {e}", flush=True)
                continue
            for p in paths.values():
                os.makedirs(p, exist_ok=True)
            dets, walls = [], []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = proc.set_image(img)
                for p in prompts:
                    o = proc.set_text_prompt(prompt=p["prompt"], state=state)
                    scores = o["scores"].float().cpu().numpy()
                    masks = o["masks"].squeeze(1).cpu().numpy()
                    for s, m in zip(scores, masks):
                        m = drop_specks(m, speck) if s >= p["min_score"] else None
                        if m is None or not m.any():
                            continue
                        if p.get("suppress"):
                            walls.append(m)
                        else:
                            dets.append({"id": int(p["coco_id"]), "score": float(s), "mask": m})
            dets = suppress(dedup(dets, dedup_iou, dedup_nest), walls, dedup_nest)
            seg, det = yolo_lines(dets, (img.height, img.width), eps)
            _link_or_copy(src, os.path.join(paths["images"], os.path.basename(src)))
            with open(os.path.join(paths["labels_det"], stem + ".txt"), "w") as f:
                f.write("".join(l + "\n" for l in det))
            with open(seg_path, "w") as f:  # written last: its existence marks the image done
                f.write("".join(l + "\n" for l in seg))
            n_obj += len(dets)
            if (k + 1) % 50 == 0 or k + 1 == len(items):
                print(f"{scene}: {k + 1}/{len(items)} images, {n_obj} new objects, "
                      f"{time.time() - t0:.0f}s", flush=True)
        n_img, n_all = scene_counts(root, scene)
        index[scene].update(kind="session" if is_session(src_dir) else "images", images=n_img,
                            objects=n_all, updated=datetime.datetime.now().isoformat(timespec="seconds"))
        save_index(root, index)
        print(f"{scene}: {n_img} images, {n_all} objects in {root} ({len(index)} scenes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="session dirs, folders of sessions, or image folders")
    ap.add_argument("--out", default="output", help="output root; the dataset is <out>/<export.version>")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--prompts", default="config/prompts.yaml")
    ap.add_argument("--limit", type=int, default=0, help="images per input (0 = all)")
    ap.add_argument("--overwrite", action="store_true", help="relabel images already labelled")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    prompts, names = load_prompts(a.prompts)
    run(a.inputs, a.out, cfg, prompts, names, a.limit, a.overwrite)


if __name__ == "__main__":
    main()
