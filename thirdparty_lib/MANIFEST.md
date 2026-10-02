# thirdparty_lib manifest

Vendored as a git submodule pinned to an exact commit, installed **editable** into the
`micropilot_2d_annotator` conda env by `scripts/setup_env.sh`.

| Library | Upstream | Pinned commit | License | Why needed | Install |
|---|---|---|---|---|---|
| sam3 | github.com/facebookresearch/sam3 | `8f0b7f4` (same as micropilot_3d_annotation) | **SAM License** (custom Meta) | Text-prompted instance segmentation (SAM 3.1 image model) | `pip install -e ./sam3`; also needs `setuptools<81` (`pkg_resources`), `pycocotools`, `einops`, `psutil` (undeclared imports). Checkpoint via `make ckpt` into `checkpoints/`, not committed |

| yolov5 | github.com/ultralytics/yolov5 | `4add2af` | **AGPL-3.0** | `examples/train_yolov5.sh`: train the original YOLOv5 on the exported boxes | not installed, run as a script; needs `ultralytics==8.4.165` (installed `--no-deps`) + `pandas`, `seaborn` from environment.yaml |

Bumping the sam3 pin changes every label: re-run `make annotate LIMIT=...` on one session and diff the
labels before committing a new SHA.

## SAM License, not Apache-2.0
Royalty-free use, modification and redistribution, commercial use not prohibited. But the license
propagates to derivative works (§1.b.i), publications must acknowledge SAM (§1.b.ii), and it bans
military/weapons end uses (§1.b.v). Full notes: `micropilot_3d_annotation/thirdparty_lib/MANIFEST.md`.

## AGPL-3.0: YOLOv5 and the `ultralytics` package
Only the `examples/` trainers use them; the annotation pipeline does not import either. Training
with them is fine internally, but shipping them, or a service built on them, means releasing the
combined source under AGPL-3.0 or buying an Ultralytics Enterprise licence.
