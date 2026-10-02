import os
import sys

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from prepare import prepare  # noqa: E402


def test_prepare_holds_out_scenes_and_never_writes_the_dataset(tmp_path):
    ds = tmp_path / "v1.0-yolo"
    for scene, group in [("a_synth", ""), ("s1", "fl"), ("s2", "fl")]:
        for sub in ("images", "labels", "labels_det"):
            (ds / sub / scene / group).mkdir(parents=True)
        for i in range(4):
            (ds / "images" / scene / group / f"{i}.jpg").write_bytes(b"")
            (ds / "labels" / scene / group / f"{i}.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
            (ds / "labels_det" / scene / group / f"{i}.txt").write_text("0 0.15 0.15 0.1 0.1\n")
    (ds / "data.yaml").write_text(yaml.safe_dump({"names": {0: "person"}}))
    before = sorted(p for p in ds.rglob("*"))

    data = yaml.safe_load(open(prepare(str(ds), limit=6)))
    out = tmp_path / "train" / "v1.0-yolo-detect"
    assert data["path"] == str(out) and data["names"] == {0: "person"}
    train = (out / "train.txt").read_text().split()
    val = (out / "val.txt").read_text().split()
    assert len(train) == 6 and {p.split("/images/")[1].split("/")[0] for p in train} == {"a_synth", "s1"}  # spread, not first 6
    assert len(val) == 4 and all("/images/s2/fl/" in p for p in val)  # last scene held out
    label = val[0].replace("/images/", "/labels/").replace(".jpg", ".txt")
    assert open(label).read().count(" ") == 4  # detect reads labels_det/
    assert sorted(p for p in ds.rglob("*")) == before

    prepare(str(ds), task="segment", val_scenes=["a_synth"])
    assert "/images/a_synth/" in (tmp_path / "train" / "v1.0-yolo-segment" / "val.txt").read_text()
    with pytest.raises(SystemExit):
        prepare(str(ds), out=str(ds / "split"))
    with pytest.raises(SystemExit):
        prepare(str(ds), val_scenes=["nope"])
