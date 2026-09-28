# micropilot_2d_annotation

SAM 3.1 text-prompted segmentation of session camera images → YOLO labels (boxes + masks).
The 2D sibling of `micropilot_3d_annotation`: same session data, same SAM3 pin, but images only —
no LiDAR, no sync, no tracking. Every `<session>/cameras/<cam>_camera_raw/*.jpg` is labelled on its own.

## Setup

```bash
make setup        # conda env micropilot_2d_annotator -> SAM3 submodule -> editable installs -> verify -> checkpoint
make verify-env   # includes one real SAM3 inference once the checkpoint exists
make test
```

The checkpoint comes from the gated `facebook/sam3.1` HF repo: accept the licence, `hf auth login`,
then `make ckpt`. It is symlinked from the HF cache, so a machine that already ran the 3D pipeline
does not download it again. SAM3 license notes: [thirdparty_lib/MANIFEST.md](thirdparty_lib/MANIFEST.md).

## Run

```bash
make annotate                                              # default INPUTS: every session under ../micropilot_3d_annotation/data
make annotate INPUTS=../micropilot_3d_annotation/data/session_2026-08-12_17-22-46 LIMIT=50
make annotate INPUTS="/path/to/image_folder /path/to/other_session"
```

Each input is auto-detected:

| Input | Detected by | Groups |
|---|---|---|
| session | `cameras/<cam>_camera_raw/` exists | one per camera in `cameras:` (timestamp order) |
| folder of sessions | sub-folders are sessions | each session |
| image folder | anything else; `.jpg .jpeg .png .bmp`, recursive | one per sub-folder (`a/b` → `a__b`) |

Every input is a **scene** merged into the same dataset, so new data appends to what is there:
other scenes are kept, re-running a scene resumes it (only unlabelled images run; `OVERWRITE=1`
relabels). A different folder with an existing scene's name becomes `<name>_2`. The class table may
only grow: a prompts change that renumbers existing ids is refused — use a new `export.version`.

~0.5 s/image on an RTX PRO 4000 with the 14 default prompts, i.e. ~48 min for a 6 × 948-image
session; `frame_stride` thins it.

## Debug

```bash
make debug                       # every scene, 12 evenly spaced renders per camera / subfolder
make debug SCENE=session_2026-08-12_17-22-46 N=0      # one scene, every image
```

Draws the exported labels back onto their images (filled mask + outline, box, class name), so it shows
exactly what a trainer will read. Writes `output/_debug/<scene>/<group>/<name>.jpg` plus a grid
`output/_debug/<scene>/index.jpg`, and prints images / empty images / objects per class per scene.

## Review and correct — `make annotator-gui`

```bash
make annotator-gui                     # opens output/v1.0-yolo at http://localhost:5183
make annotator-gui GUI_VERSION=v1.0-yolo-reviewed   # continue a review explicitly
make kill-gui                          # free ports 8010 / 5183 if a crashed run held them
```

Web editor built like the 3D annotator (same layout and conventions): scene + camera picker, frame
slider, camera strip, object list. Select / move / resize boxes, drag vertices (Shift+click an edge
adds one, Alt+click deletes one), draw a box (B) or polygon (P), change class, delete / restore,
remove a mask, revert an object or frame, undo / redo per frame (Ctrl+Z / Ctrl+Y or Ctrl+Shift+Z;
one drag = one step; inside an unfinished polygon Ctrl+Z removes the last point), and **A** marks a
frame reviewed unchanged. Shortcuts are
listed in the footer.

The source version is never written. The first save creates `<version>-reviewed` as a complete
dataset (images hard-linked, labels copied) and edits land there; `reviewed.json` records which
frames were reviewed and when. Restarting resumes the review, and scenes annotated later are synced
in. Import dataset… opens any folder with `data.yaml`, `images/` and `labels/`. The backend listens
on 127.0.0.1 only.

## Output (Ultralytics layout)

Like the 3D export's `output/v1.0-annotated/`, one versioned dataset under `OUT`:

```
output/v1.0-yolo/                                  export.version in config/default.yaml
  data.yaml                                        names: COCO-80 (0-79) + extensions (80+)
  scenes.json                                      scene -> source, kind, images, objects, updated
  images/<scene>/<group>/<name>.<ext>              hard link to the source (copy across filesystems)
  labels/<scene>/<group>/<name>.txt                YOLO-seg: id x1 y1 x2 y2 ...  (mask polygon)
  labels_det/<scene>/<group>/<name>.txt            YOLO-det: id cx cy w h        (tight box of the full mask)
```

`labels/` is what Ultralytics reads for both `segment` and `detect` training. `labels_det/` is the
box-only set; its boxes come from the whole mask, so they stay right when a split mask (object
behind a pole) is joined into one polygon.

## Prompts — [config/prompts.yaml](config/prompts.yaml)

One row per SAM3 prompt; `coco_id` is the YOLO class id (Ultralytics COCO-80, 0-based) and `name`
must be that COCO name — checked at load. Several prompts can share a class: `golf cart`
is labelled `car` (2), `trailer` / `construction vehicle` are `truck` (7). Classes COCO lacks
(traffic cone, barrier, stroller) take contiguous ids from 80. When two prompts hit the same object
(mask IoU ≥ `dedup_iou`), the higher score keeps it. Within a class, SAM3 also returns a row of
barrier units as one group mask plus each unit: a mask covered by ≥ 2 nested same-class masks
(`dedup_nest`) is dropped as the group, and a single nested mask is dropped as a part of its parent.

Rows with `suppress: true` are never exported: any detection lying ≥ `dedup_nest` inside their mask is
dropped. `mural` (≥ 0.5) removes vehicles painted on walls, which SAM3 otherwise labels as trucks and
cars. Thresholds and rejected alternatives are recorded next to each row in the prompts file.
