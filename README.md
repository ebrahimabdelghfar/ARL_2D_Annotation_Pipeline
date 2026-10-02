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

## Synthetic images — `make synth`

```bash
make synth                                      # renders config/synth.yaml -> data/synthetic/golf/
make synth N=6                                  # quick look at the first 6
make synth SYNTH=config/my_scene.yaml SAMPLE="/path/to/other_camera/*.jpg"
make annotate INPUTS=data/synthetic/golf        # label them like any image folder
```

What to render lives in [config/synth.yaml](config/synth.yaml): `name`, `n`, `seed`, the `prompt`, and
`variations`, a set of axes (weather, time of day, crowd, ...) whose values are appended to the
prompt. Each image gets one value per axis, and every combination is used equally often, in an
order shuffled by `seed`: an `n` that is a multiple of the combination count (90 in the shipped
file) is balanced. Add, remove or rename axes freely; `""` is a value that adds nothing. For
another scene, copy the file and change `name`.

FLUX.1-schnell (Apache-2.0, gated: accept its terms on Hugging Face once; ~34 GB in the HF cache)
renders the prompt, then the images get the look of the camera that shot `sample` (a glob in the config, or `SAMPLE=`). The sample only
supplies how an image is captured, never what is in it:

| From the sample | How | Applied as |
|---|---|---|
| size, K, distortion D | session frame: its `<cam>_camera_info/<stem>.csv`; other image: EXIF 35 mm focal, else the config's `hfov` | render at that size, then remap with D (barrel/pincushion of the raw image) |
| sharpness | gradient drop under one extra σ=1 blur, strongest 2 % edges | Gaussian blur (optics) or unsharp mask (ISP sharpening), found by bisection to the same value |
| sensor noise | per YCbCr channel var = a·Y + b from flat 8×8 blocks | Poisson-Gaussian noise, gain re-measured after JPEG until it matches |
| JPEG | the sample's own quantization tables + chroma subsampling | same encoder settings (PNG sample → PNG out) |

Up to 16 samples, evenly thinned, are pooled for the noise and sharpness estimates. Output is
`data/synthetic/<name>/<i>.jpg` plus `generation.json`: the settings, the measured profile, and for
every image its seed (`seed + i`), variation and full prompt, so the set can be split by condition.
Re-running resumes and only renders the missing images; a bigger `n` appends. Changing the prompt,
variations or seed under an existing `name` is refused. The noise is the sample's: a daylight sample
gives dusk and rain images daylight-level noise. ~17 s/image, 17 GB VRAM peak on an RTX PRO 4000 (fp8 weight storage + CPU offload).

Prompts: describe the viewpoint ("eye-level street view along the cart path, wide angle, everything
in focus"), never the camera. "photo from a camera mounted on a golf cart" draws the camera into
the frame, and without a viewpoint FLUX defaults to elevated, telephoto, shallow-focus shots.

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

## Train — [examples/](examples/)

```bash
python examples/train.py                                   # Ultralytics yolo26n, boxes, 50 epochs
python examples/train.py --model yolo11s-seg.pt            # a -seg model trains on the masks
python examples/train.py --epochs 1 --limit 200            # smoke run
examples/train_yolov5.sh                                   # original YOLOv5 (thirdparty_lib/yolov5), yolov5s
EPOCHS=1 LIMIT=200 examples/train_yolov5.sh --cache ram    # extra args go to yolov5/train.py
```

Run them inside the env (`make shell`, or `conda activate micropilot_2d_annotator` with `PYTHONPATH`
unset). Both first run [examples/prepare.py](examples/prepare.py), which builds the train/val split
in `output/train/<version>-<detect|segment>/` and never writes into the dataset: whole scenes are held
out for val (default: the last scene by name; `--val-scenes` / `VAL_SCENES=` to choose), since frames
of one scene are near-duplicates. Detection reads `labels_det/`, segmentation `labels/`. Runs land in
`output/runs/`, downloaded weights in `checkpoints/`. Both scripts set `YOLO_AUTOINSTALL=false`:
YOLOv5's requirements check would otherwise pip-install `opencv-python`, which pulls numpy 2 over
SAM3's pin. Ultralytics and YOLOv5 are AGPL-3.0, see [thirdparty_lib/MANIFEST.md](thirdparty_lib/MANIFEST.md).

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
