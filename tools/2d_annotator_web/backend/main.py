#!/usr/bin/env python
"""FastAPI backend for the web 2D annotator (`make annotator-gui`).

Serves a YOLO dataset written by `make annotate` (`$DATAROOT/$VERSION`: images/, labels/,
labels_det/, data.yaml) for review. Same contract as the 3D annotator: saving never touches the
source version. Edits land in a sibling version (`$TO_VERSION`, default `<version>-reviewed`)
that is kept a COMPLETE dataset — every source file it does not hold yet is linked (images) or
copied (labels) in on load and on save, so it trains as-is and picks up newly annotated scenes.
A review is thrown away by deleting that one directory.

Wire format is pixels: {cls, polygon: [[x, y], ...] | null, box: [x0, y0, x1, y1]}. On disk
labels/ holds the polygon (a box-only object is written as its rectangle, since Ultralytics reads
labels/ for both tasks) and labels_det/ the box, both normalized.
"""

from __future__ import annotations

import datetime
import glob
from contextlib import asynccontextmanager
import json
import math
import os
import shutil
import tempfile

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from micropilot_2d_annotator.cli import _stamp_key

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATAROOT = os.environ.get("DATAROOT", os.path.join(_REPO, "output"))
VERSION = os.environ.get("VERSION", "v1.0-yolo")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
REVIEW_INDEX = "reviewed.json"


def reviewed_name(version: str) -> str:
    return version if version.endswith("-reviewed") else f"{version}-reviewed"


def is_version_dir(path: str) -> bool:
    return (os.path.isfile(os.path.join(path, "data.yaml"))
            and os.path.isdir(os.path.join(path, "images")) and os.path.isdir(os.path.join(path, "labels")))


def _order(name: str):
    try:
        return (0, *_stamp_key(name), "")
    except ValueError:  # not a `<sec>_<ns>` session stamp: plain name order
        return (1, 0, 0, name)


def _write_text(path: str, text: str) -> None:
    """Temp file + os.replace: a new inode every time, so a label hard-linked from the source can
    never be modified through the review, and an interrupted save leaves the old file whole."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def sync(src: str, dst: str) -> int:
    """Bring into `dst` every source file it lacks. Never overwrites a label: those are the review."""
    n = 0
    for sub in ("images", "labels", "labels_det"):
        for root, _, files in os.walk(os.path.join(src, sub)):
            out = os.path.join(dst, os.path.relpath(root, src))
            for f in files:
                target = os.path.join(out, f)
                if os.path.exists(target):
                    continue
                os.makedirs(out, exist_ok=True)
                if sub == "images":
                    try:
                        os.link(os.path.join(root, f), target)
                    except OSError:  # other filesystem
                        shutil.copy2(os.path.join(root, f), target)
                else:
                    shutil.copyfile(os.path.join(root, f), target)
                n += 1
    for f in ("data.yaml", "scenes.json"):
        if os.path.isfile(os.path.join(src, f)):
            with open(os.path.join(src, f)) as fh:
                text = fh.read()
            if f == "data.yaml":
                cfg = yaml.safe_load(text)
                cfg.pop("path", None)  # root = data.yaml's folder, portable across machines
                text = yaml.safe_dump(cfg, sort_keys=False)
            _write_text(os.path.join(dst, f), text)
    return n


class State:
    def __init__(self, dataroot: str, source: str):
        self.dataroot = os.path.abspath(dataroot)
        self.source_version = source
        self.to_version = reviewed_name(source)
        self.error: str | None = None
        self.names: dict[int, str] = {}
        self.scenes: dict[str, dict[str, list[str]]] = {}  # scene -> group -> frame ids
        self.reviewed: dict[str, str] = {}
        self.used: set[int] = set()  # class ids present in any label, for colours + class picker
        self.version = source

    @property
    def vdir(self) -> str:
        return os.path.join(self.dataroot, self.version)

    def load(self) -> None:
        src = os.path.join(self.dataroot, self.source_version)
        dst = os.path.join(self.dataroot, self.to_version)
        # resume a review in progress, topped up with anything annotated since
        if self.to_version != self.source_version and os.path.isdir(dst):
            if is_version_dir(src):
                added = sync(src, dst)
                if added:
                    print(f"synced {added} new files from {self.source_version} into {self.to_version}")
            self.version = self.to_version
        if not is_version_dir(self.vdir):
            raise FileNotFoundError(f"no YOLO dataset (data.yaml + images/ + labels/) at {self.vdir}")
        with open(os.path.join(self.vdir, "data.yaml")) as f:
            self.names = {int(k): v for k, v in yaml.safe_load(f)["names"].items()}
        self.scenes = {}
        img_root = os.path.join(self.vdir, "images")
        for root, dirs, files in os.walk(img_root):
            dirs.sort()
            rel = os.path.relpath(root, img_root)
            if rel == ".":
                scene, group = "(root)", ""
            else:
                scene, _, group = rel.partition(os.sep)
            stems = sorted((os.path.splitext(f)[0] for f in files if f.lower().endswith(IMAGE_EXT)), key=_order)
            if stems:
                prefix = "" if rel == "." else rel + "/"
                self.scenes.setdefault(scene, {})[group] = [prefix + s for s in stems]
        self.used = {int(r[0]) for p in glob.glob(os.path.join(self.vdir, "labels", "**", "*.txt"), recursive=True)
                     for r in _read(p)}
        path = os.path.join(self.vdir, REVIEW_INDEX)
        self.reviewed = json.load(open(path)) if os.path.isfile(path) else {}

    # ------------------------------------------------------------------ one frame
    def paths(self, fid: str) -> tuple[str, str, str]:
        """(image, labels, labels_det) for a frame id, refusing anything outside the dataset."""
        if not fid or fid.startswith("/") or ".." in fid.split("/"):
            raise HTTPException(status_code=400, detail=f"bad frame id {fid!r}")
        hits = [p for p in glob.glob(glob.escape(os.path.join(self.vdir, "images", fid)) + ".*")
                if p.lower().endswith(IMAGE_EXT)]
        if not hits:
            raise HTTPException(status_code=404, detail=f"no image for {fid}")
        img = os.path.realpath(hits[0])
        if not img.startswith(os.path.realpath(self.vdir) + os.sep):
            raise HTTPException(status_code=400, detail=f"{fid} resolves outside the dataset")
        return (hits[0], os.path.join(self.vdir, "labels", fid + ".txt"),
                os.path.join(self.vdir, "labels_det", fid + ".txt"))


def _read(path: str) -> list[list[float]]:
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [[float(v) for v in line.split()] for line in f if line.strip()]


def _bbox(pts: list[list[float]]) -> list[float]:
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _iou(a: list[float], b: list[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_objects(seg_path: str, det_path: str, w: int, h: int) -> list[dict]:
    """Pair each polygon with its box: same class, best box overlap. A box left over is box-only."""
    objs, boxes = [], []
    for row in _read(seg_path):
        cls, vals = int(row[0]), row[1:]
        if len(vals) == 4:  # a detect-format line inside labels/
            cx, cy, bw, bh = vals
            boxes.append((cls, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
            continue
        poly = [[vals[i] * w, vals[i + 1] * h] for i in range(0, len(vals) - 1, 2)]
        objs.append({"cls": cls, "polygon": poly, "box": _bbox(poly)})
    for cls, cx, cy, bw, bh in (r[:5] for r in _read(det_path)):
        boxes.append((int(cls), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    free = list(objs)
    for cls, box in boxes:
        best = max((o for o in free if o["cls"] == cls), key=lambda o: _iou(o["box"], box), default=None)
        if best is not None and _iou(best["box"], box) > 0.3:
            best["box"] = box  # the mask's own box, which the polygon only approximates
            free.remove(best)
        else:
            objs.append({"cls": cls, "polygon": None, "box": box})
    return objs


# ---------------------------------------------------------------------------- app

ST = State(DATAROOT, VERSION)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        ST.load()
        print(f"loaded {ST.vdir}: {len(ST.scenes)} scenes")
    except Exception as e:  # noqa: BLE001 - reported to the UI via /api/health
        ST.error = f"{type(e).__name__}: {e}"
        print(f"ERROR: {ST.error}")
    yield


app = FastAPI(lifespan=lifespan)


def require_loaded() -> None:
    if ST.error:
        raise HTTPException(status_code=503, detail=ST.error)


@app.get("/api/health")
def health():
    return {
        "ok": ST.error is None, "error": ST.error, "dataroot": ST.dataroot,
        "version": ST.version, "source_version": ST.source_version, "to_version": ST.to_version,
        "n_scenes": len(ST.scenes),
        "n_images": sum(len(f) for g in ST.scenes.values() for f in g.values()),
        "n_reviewed": len(ST.reviewed),
    }


@app.get("/api/classes")
def classes():
    require_loaded()
    return [{"id": k, "name": v, "used": k in ST.used} for k, v in sorted(ST.names.items())]


@app.get("/api/scenes")
def scenes():
    require_loaded()
    return [{"name": s, "groups": [{"name": g, "n": len(f)} for g, f in groups.items()]}
            for s, groups in sorted(ST.scenes.items())]


@app.get("/api/frames")
def frames(scene: str, group: str = ""):
    require_loaded()
    ids = ST.scenes.get(scene, {}).get(group)
    if ids is None:
        raise HTTPException(status_code=404, detail=f"no group {group!r} in scene {scene!r}")
    out = []
    for fid in ids:
        n = len(_read(os.path.join(ST.vdir, "labels", fid + ".txt")))
        out.append({"id": fid, "n_objects": n, "reviewed": fid in ST.reviewed})
    return out


@app.get("/api/labels/{fid:path}")
def labels(fid: str):
    require_loaded()
    img, seg, det = ST.paths(fid)
    with Image.open(img) as im:
        w, h = im.size
    return {"id": fid, "width": w, "height": h, "objects": read_objects(seg, det, w, h),
            "reviewed": ST.reviewed.get(fid)}


@app.get("/api/image/{fid:path}")
def image(fid: str):
    require_loaded()
    return FileResponse(ST.paths(fid)[0], headers={"Cache-Control": "public, max-age=600"})


@app.get("/api/logo")
def logo():
    path = os.path.join(_REPO, "logo", "images.jpeg")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Logo not found")
    return FileResponse(path)


# ---------------------------------------------------------------------------- import

@app.get("/api/browse")
def browse(path: str | None = None):
    target = os.path.abspath(os.path.expanduser((path or ST.dataroot).strip()))
    if is_version_dir(target):
        target = os.path.dirname(target)
    if not os.path.isdir(target):
        raise HTTPException(status_code=404, detail=f"not a directory: {target}")
    try:
        names = sorted(n for n in os.listdir(target)
                       if not n.startswith(".") and os.path.isdir(os.path.join(target, n)))
    except OSError as e:
        raise HTTPException(status_code=403, detail=f"{type(e).__name__}: {e}") from e
    parent = os.path.dirname(target)
    return {"path": target, "parent": parent if parent != target else None, "dirs": names,
            "versions": [n for n in names if is_version_dir(os.path.join(target, n))]}


class LoadRequest(BaseModel):
    dataroot: str
    version: str


@app.post("/api/dataset/load")
def load_dataset(request: LoadRequest):
    """Loaded into a fresh State that replaces the live one only on success."""
    global ST
    st = State(os.path.abspath(os.path.expanduser(request.dataroot.strip())), request.version.strip())
    try:
        st.load()
    except Exception as e:  # noqa: BLE001 - a bad dataset must not take the loaded one down
        raise HTTPException(status_code=422, detail=f"{type(e).__name__}: {e}") from e
    ST = st
    print(f"loaded {ST.vdir}: {len(ST.scenes)} scenes")
    return health()


# ---------------------------------------------------------------------------- save

class WireObject(BaseModel):
    cls: int
    polygon: list[list[float]] | None = None
    box: list[float]


class FrameEdit(BaseModel):
    id: str
    objects: list[WireObject]


class SaveRequest(BaseModel):
    frames: list[FrameEdit]


def _lines(objs: list[WireObject], w: int, h: int) -> tuple[str, str]:
    seg, det = [], []
    for o in objs:
        if o.cls not in ST.names:
            raise HTTPException(status_code=400, detail=f"unknown class id {o.cls}")
        vals = [*o.box, *(v for p in (o.polygon or []) for v in p)]
        if len(o.box) != 4 or not all(math.isfinite(v) for v in vals):
            raise HTTPException(status_code=400, detail="box must be 4 finite numbers")
        x0, y0 = max(0.0, min(o.box[0], o.box[2])), max(0.0, min(o.box[1], o.box[3]))
        x1, y1 = min(float(w), max(o.box[0], o.box[2])), min(float(h), max(o.box[1], o.box[3]))
        if x1 - x0 < 1 or y1 - y0 < 1:
            raise HTTPException(status_code=400, detail=f"degenerate box {o.box}")
        poly = o.polygon if o.polygon and len(o.polygon) >= 3 else [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        seg.append(f"{o.cls} " + " ".join(f"{min(max(x / w, 0.0), 1.0):.6f} {min(max(y / h, 0.0), 1.0):.6f}"
                                          for x, y in poly))
        det.append(f"{o.cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return "".join(l + "\n" for l in seg), "".join(l + "\n" for l in det)


@app.post("/api/save")
def save(request: SaveRequest):
    require_loaded()
    src = os.path.join(ST.dataroot, ST.source_version)
    if ST.to_version != ST.source_version:  # else: a `-reviewed` version, reviewed in place
        dst = os.path.join(ST.dataroot, ST.to_version)
        n = sync(src, dst)  # the first save forks the whole source; later ones top it up
        if ST.version != ST.to_version:
            print(f"created {dst} ({n} files)")
            ST.version = ST.to_version
    written = {}
    for fe in request.frames:  # validate every frame before writing any
        img, seg, det = ST.paths(fe.id)
        with Image.open(img) as im:
            written[fe.id] = (seg, det, *_lines(fe.objects, *im.size))
    now = datetime.datetime.now().isoformat(timespec="seconds")
    for fid, (seg, det, seg_text, det_text) in written.items():
        _write_text(det, det_text)
        _write_text(seg, seg_text)
        ST.reviewed[fid] = now
    ST.used |= {o.cls for f in request.frames for o in f.objects}
    _write_text(os.path.join(ST.vdir, REVIEW_INDEX), json.dumps(ST.reviewed, indent=1, sort_keys=True))
    return {"version": ST.version, "frames": len(written),
            "objects": sum(len(f.objects) for f in request.frames)}
