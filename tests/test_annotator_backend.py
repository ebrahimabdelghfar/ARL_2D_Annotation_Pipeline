import importlib.util
import os
import sys

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

BACKEND = os.path.join(os.path.dirname(__file__), "..", "tools", "2d_annotator_web", "backend", "main.py")


def _dataset(root, scene="s1"):
    v = root / "v1.0-yolo"
    for sub in ("images", "labels", "labels_det"):
        (v / sub / scene / "fm").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 100)).save(v / "images" / scene / "fm" / "1_5.jpg")
    # a car polygon + its box, and a box-only cone
    (v / "labels" / scene / "fm" / "1_5.txt").write_text("2 0.1 0.1 0.3 0.1 0.3 0.5 0.1 0.5\n")
    (v / "labels_det" / scene / "fm" / "1_5.txt").write_text("2 0.2 0.3 0.2 0.4\n80 0.8 0.5 0.1 0.2\n")
    (v / "data.yaml").write_text(yaml.safe_dump({"path": str(v), "names": {2: "car", 80: "traffic cone"}}))
    return v


def _client(root, monkeypatch):
    monkeypatch.setenv("DATAROOT", str(root))
    spec = importlib.util.spec_from_file_location("annotator_backend", BACKEND)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # pydantic resolves the postponed annotations through it
    spec.loader.exec_module(mod)
    return TestClient(mod.app)


def test_review_forks_and_never_writes_source(tmp_path, monkeypatch):
    src = _dataset(tmp_path)
    before = {p: p.read_bytes() for p in src.rglob("*.txt")}
    with _client(tmp_path, monkeypatch) as c:
        assert c.get("/api/health").json()["version"] == "v1.0-yolo"
        objs = c.get("/api/labels/s1/fm/1_5").json()["objects"]
        assert [(o["cls"], o["polygon"] is None) for o in objs] == [(2, False), (80, True)]
        assert objs[0]["box"] == pytest.approx([20, 10, 60, 50])

        objs[1]["cls"] = 2  # relabel the cone as a car, drop nothing, add a box
        objs.append({"cls": 80, "polygon": None, "box": [100, 20, 120, 60]})
        assert c.post("/api/save", json={"frames": [{"id": "s1/fm/1_5", "objects": objs}]}).status_code == 200
        assert c.get("/api/health").json()["version"] == "v1.0-yolo-reviewed"

        assert c.get("/api/labels/..%2Fx").status_code in (400, 404)
        bad = [{"cls": 5, "polygon": None, "box": [0, 0, 10, 10]}]  # 5 is not in data.yaml
        assert c.post("/api/save", json={"frames": [{"id": "s1/fm/1_5", "objects": bad}]}).status_code == 400

    rev = tmp_path / "v1.0-yolo-reviewed"
    assert {p: p.read_bytes() for p in src.rglob("*.txt")} == before
    assert os.path.samefile(rev / "images/s1/fm/1_5.jpg", src / "images/s1/fm/1_5.jpg")
    det = (rev / "labels_det/s1/fm/1_5.txt").read_text().split("\n")
    assert [line.split()[0] for line in det if line] == ["2", "2", "80"]
    assert len((rev / "labels/s1/fm/1_5.txt").read_text().splitlines()) == 3  # box-only -> rectangle

    # restart: resumes the review, and a scene annotated meanwhile is synced in
    _dataset(tmp_path, scene="s2")
    with _client(tmp_path, monkeypatch) as c:
        h = c.get("/api/health").json()
        assert (h["version"], h["n_scenes"], h["n_reviewed"]) == ("v1.0-yolo-reviewed", 2, 1)
        assert len(c.get("/api/labels/s1/fm/1_5").json()["objects"]) == 3
