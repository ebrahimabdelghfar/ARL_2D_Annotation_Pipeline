import os

import cv2
import numpy as np
import pytest
import yaml

from micropilot_2d_annotator.cli import (COCO80, _stamp_key, dedup, expand_inputs, list_images,
                                         load_prompts, scene_name, suppress, write_data_yaml,
                                         yolo_lines)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_prompts_ids():
    rows, names = load_prompts(os.path.join(ROOT, "config/prompts.yaml"))
    golf = next(r for r in rows if r["prompt"] == "golf cart")
    assert (golf["coco_id"], golf["name"]) == (2, "car")
    assert names[:80] == COCO80 and names[80] == "traffic cone"


def test_prompts_reject_wrong_name(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("classes:\n  - {coco_id: 2, name: golf_cart, prompt: golf cart, min_score: 0.3}\n")
    with pytest.raises(SystemExit):
        load_prompts(str(p))


def test_stamp_order_unpadded_ns():
    a, b = "1786540967_53539256.jpg", "1786540967_154021816.jpg"  # 0.054 s before 0.154 s
    assert sorted([b, a], key=_stamp_key) == [a, b]


def test_split_mask_one_polygon_covers_both_parts():
    m = np.zeros((100, 200), bool)
    m[10:50, 10:60] = m[10:50, 120:190] = True  # a car split by a pole
    dets = [{"id": 2, "score": 0.9, "mask": m}]
    seg, det = yolo_lines(dets, m.shape, 1.0)
    assert det == ["2 0.500000 0.300000 0.900000 0.400000"]
    xy = np.array(seg[0].split()[1:], float).reshape(-1, 2) * [200, 100]
    back = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(back, [np.round(xy).astype(np.int32)], 1)
    assert (back.astype(bool) == m).mean() > 0.99


def test_dedup_keeps_higher_score():
    m = np.zeros((10, 10), bool)
    m[2:8, 2:8] = True
    dets = [{"id": 2, "score": 0.5, "mask": m}, {"id": 7, "score": 0.8, "mask": m},
            {"id": 0, "score": 0.4, "mask": ~m}]
    assert [d["id"] for d in dedup(dets, 0.7, 0.8)] == [7, 0]


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_input_detection(tmp_path):
    for cam in ("fl", "fm"):
        _touch(tmp_path / "data/session_a/cameras" / f"{cam}_camera_raw" / "1_5.jpg")
    _touch(tmp_path / "pics/a.png")
    _touch(tmp_path / "pics/day2/b.JPG")
    _touch(tmp_path / "pics/day2/notes.txt")
    data, pics = str(tmp_path / "data"), str(tmp_path / "pics")
    assert expand_inputs([data, pics]) == [os.path.join(data, "session_a"), pics]
    assert [g for g, _ in list_images(os.path.join(data, "session_a"), ["fl", "fm"], 1)] == ["fl", "fm"]
    assert [(g, os.path.basename(p)) for g, p in list_images(pics, [], 1)] == [("", "a.png"), ("day2", "b.JPG")]


def test_scene_name_same_basename_other_source(tmp_path):
    index = {"pics": {"source": "/elsewhere/pics"}}
    assert scene_name(index, str(tmp_path / "pics")) == "pics_2"
    assert scene_name({"pics": {"source": str(tmp_path / "pics")}}, str(tmp_path / "pics")) == "pics"


def test_class_table_append_only(tmp_path):
    write_data_yaml(str(tmp_path), COCO80 + ["traffic cone"])
    write_data_yaml(str(tmp_path), COCO80 + ["traffic cone", "barrier"])  # appended class: ok
    assert "path" not in yaml.safe_load((tmp_path / "data.yaml").read_text())  # portable root
    with pytest.raises(SystemExit):
        write_data_yaml(str(tmp_path), COCO80 + ["barrier"])  # id 80 renamed: refused


def test_dedup_group_vs_units():
    unit_a, unit_b, group = (np.zeros((10, 20), bool) for _ in range(3))
    unit_a[2:8, 1:9] = unit_b[2:8, 11:19] = group[2:8, 1:19] = True
    dets = [{"id": 81, "score": 0.7, "mask": group}, {"id": 81, "score": 0.4, "mask": unit_a},
            {"id": 81, "score": 0.4, "mask": unit_b}]
    assert [d["mask"].sum() for d in dedup(dets, 0.7, 0.8)] == [48, 48]  # group dropped
    assert [d["score"] for d in dedup(dets[:2], 0.7, 0.8)] == [0.7]      # lone piece dropped
    other = {"id": 0, "score": 0.5, "mask": unit_a}                       # other class: untouched
    assert len(dedup([dets[0], other], 0.7, 0.8)) == 2


def test_suppress_drops_only_what_lies_inside():
    wall = np.zeros((10, 20), bool)
    wall[:, :10] = True
    painted, real = np.zeros((10, 20), bool), np.zeros((10, 20), bool)
    painted[2:6, 2:8] = True    # inside the mural
    real[4:10, 6:16] = True     # a car in front of it, mostly outside
    dets = [{"id": 7, "score": 0.5, "mask": painted}, {"id": 2, "score": 0.9, "mask": real}]
    assert [d["id"] for d in suppress(dets, [wall], 0.8)] == [2]


def test_suppress_row_needs_no_class():
    rows, names = load_prompts(os.path.join(ROOT, "config/prompts.yaml"))
    assert any(r.get("suppress") for r in rows) and "mural" not in names
