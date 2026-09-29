import io

import cv2
import numpy as np
from PIL import Image

from micropilot_2d_annotator import synth


def _scene(seed: int, size=(640, 480)) -> np.ndarray:
    """Clean smooth image: blurred random blobs + a few hard edges, full intensity range."""
    rng = np.random.default_rng(seed)
    w, h = size
    x = cv2.resize(rng.uniform(20, 235, (12, 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(8):
        x0, y0 = rng.integers(0, w - 80), rng.integers(0, h - 80)
        x[y0: y0 + 60, x0: x0 + 60] = rng.uniform(20, 235, 3)
    return np.clip(x, 0, 255).astype(np.uint8)


def _noisy(img: np.ndarray, a: float, b: float, seed: int) -> np.ndarray:
    """Noise var a * Y + b in every YCbCr channel."""
    x = synth.to_ycc(img)
    n = np.random.default_rng(seed).standard_normal(x.shape) * np.sqrt(a * x[..., :1] + b)
    return np.clip(synth.from_ycc(x + n), 0, 255).round().astype(np.uint8)


def test_noise_fit_recovers_poisson_gaussian():
    a, b = 0.1, 4.0
    for ea, eb in synth.estimate_noise([_noisy(_scene(0), a, b, 1)]):
        for v in (40, 128, 220):
            assert abs((ea * v + eb) / (a * v + b) - 1) < 0.15, (v, ea, eb)


def test_match_sharpness_blur_and_unsharp_recovered():
    img = synth._gray(_noisy(_scene(2), 0, 1, 3))
    for t in (1.5, -1.0):  # blurred sample; ISP-sharpened sample
        assert abs(synth.match_sharpness(img, synth.sharpness(synth.soften(img, t))) - t) < 0.2, t


def test_distortion_map_identity_center_and_in_bounds():
    w, h = 1440, 928
    K = np.array([[997.1, 0, 723.4], [0, 996.7, 467.8], [0, 0, 1.0]])
    mx, my = synth.distortion_map((w, h), K, np.zeros(5))
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    assert np.abs(mx - xs).max() < 1e-2 and np.abs(my - ys).max() < 1e-2
    mx, my = synth.distortion_map((w, h), K, np.array([-0.0726, 0.124, 0.00023, 0.0016, 0]))  # session fm
    assert mx.min() >= -0.01 and mx.max() <= w - 1 + 0.01 and my.min() >= -0.01 and my.max() <= h - 1 + 0.01
    assert abs(mx[468, 723] - 723) < 0.5 and abs(my[468, 723] - 468) < 0.5  # principal point stays


def test_degrade_matches_sample_noise_through_jpeg():
    a, b = 0.05, 6.0
    buf = io.BytesIO()
    Image.fromarray(_noisy(_scene(4), a, b, 5)).save(buf, "JPEG", quality=85)
    sample = Image.open(io.BytesIO(buf.getvalue()))
    prof = {"noise": synth.estimate_noise([np.asarray(sample)]), "sharpness": 99.0,
            "jpeg": {"qtables": [list(sample.quantization[k]) for k in sorted(sample.quantization)],
                     "subsampling": 2}}
    data, info = synth.degrade(_scene(6), prof, None, seed=7)
    out = Image.open(io.BytesIO(data))
    assert out.quantization == sample.quantization  # the sample's own JPEG tables
    got = synth.estimate_noise([np.asarray(out.convert("RGB"))])
    for (ta, tb), (ga, gb) in zip(prof["noise"], got):
        assert abs((ga * 128 + gb) / (ta * 128 + tb) - 1) < 0.1, (info, ta, tb, ga, gb)


def test_ycc_roundtrip():
    x = np.random.default_rng(0).uniform(0, 255, (4, 5, 3)).astype(np.float32)
    assert np.abs(synth.from_ycc(synth.to_ycc(x)) - x).max() < 1e-3


def test_plan_covers_every_combination_evenly():
    import collections, os, yaml

    with open(os.path.join(os.path.dirname(__file__), "..", "config", "synth.yaml")) as f:
        cfg = yaml.safe_load(f)
    axes = cfg["variations"]
    n_combo = int(np.prod([len(v) for v in axes.values()]))
    plan = synth.plan(cfg, 2 * n_combo)
    counts = collections.Counter(tuple(p["variation"].values()) for p in plan)
    assert len(counts) == n_combo and set(counts.values()) == {2}
    assert synth.plan(cfg, 5) == plan[:5]  # a bigger n only appends
    p = plan[0]
    assert p["prompt"].startswith("eye-level") and all(v in p["prompt"] for v in p["variation"].values())
    assert ", ," not in "".join(q["prompt"] for q in plan)  # "" values add nothing
