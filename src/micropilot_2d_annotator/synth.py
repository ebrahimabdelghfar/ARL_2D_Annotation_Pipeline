"""Synthetic camera images: FLUX.1-schnell renders the prompt, then the sample camera's look is applied.

The sample decides how an image looks as captured — size, lens, sharpness, sensor noise, JPEG — never
what is in it: the scene comes from the prompt alone.
  profile   sample(s) -> K + D from the session's camera_info (else EXIF focal, else --hfov),
            noise var = a*Y + b per YCbCr channel, edge sharpness, JPEG quantization tables
  generate  FLUX.1-schnell at the camera's size, taken as a pinhole image
  degrade   lens distortion -> blur or sharpen to the sample's sharpness -> noise -> the sample's JPEG tables;
            sharpness and noise are matched by measuring the output with the same estimators as the sample

What to render is config/synth.yaml: a prompt plus variation axes (weather, time of day, ...); each
image gets one value per axis, every combination equally often.

Output: <out>/<i>.jpg + generation.json (settings, measured profile, per-image prompt and
variation). Label it like any image folder: `make annotate INPUTS=<out>`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import itertools
import json
import math
import os
import time

import yaml

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin
from scipy.stats import chi2

MAX_SAMPLES = 16

# Noise estimator: residual of a 7x7 sigma-1 Gaussian, variance per 8x8 block; in each intensity
# bin a low quantile of the block variances skips textured blocks.
_KS, _SIG, _BLK, _Q = 7, 1.0, 8, 0.1
_g = cv2.getGaussianKernel(_KS, _SIG)
_h = -(_g @ _g.T)
_h[_KS // 2, _KS // 2] += 1
_RES_GAIN = float((_h ** 2).sum())  # residual variance per unit white-noise variance
_Q_BIAS = chi2.ppf(_Q, _BLK * _BLK - 1) / (_BLK * _BLK - 1)  # quantile of a block variance / true


# JFIF RGB <-> YCbCr, the space JPEG quantizes in. Noise lives there: RGB channels are coupled by
# the transform and 4:2:0 chroma, so per-RGB-channel noise could not be matched independently.
_YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], np.float32)
_YCC_OFF = np.array([0, 128, 128], np.float32)


def to_ycc(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ _YCC.T + _YCC_OFF


def from_ycc(ycc: np.ndarray) -> np.ndarray:
    return (ycc - _YCC_OFF) @ np.linalg.inv(_YCC).T


def noise_blocks(img: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """-> per YCbCr channel (block luma mean, block residual variance) of an HxWx3 RGB image."""
    x = to_ycc(img)
    h, w = (s - s % _BLK for s in x.shape[:2])
    blocks = lambda a: a.reshape(h // _BLK, _BLK, w // _BLK, _BLK).transpose(0, 2, 1, 3).reshape(-1, _BLK * _BLK)
    luma = blocks(x[:h, :w, 0]).mean(1)  # sensor noise follows brightness, chroma noise included
    out = []
    for c in range(3):
        ch = x[:h, :w, c]
        out.append((luma, blocks(ch - cv2.GaussianBlur(ch, (_KS, _KS), _SIG)).var(1, ddof=1)))
    return out


def fit_noise(mu: np.ndarray, var: np.ndarray) -> tuple[float, float]:
    """Poisson-Gaussian fit var = a * Y + b (luma Y in 0..255) over blocks of one channel."""
    bins = np.clip((mu / 16).astype(int), 0, 15)
    m, v, n = [], [], []
    for i in range(16):
        sel = (bins == i) & (mu > 4) & (mu < 251)  # clipped blocks carry no noise
        if sel.sum() >= 30:
            m.append(mu[sel].mean())
            v.append(np.quantile(var[sel], _Q) / _Q_BIAS / _RES_GAIN)
            n.append(sel.sum())
    if not m:
        raise ValueError("no flat unclipped regions to measure noise on")
    a, b = np.polyfit(m, v, 1, w=np.sqrt(n)) if len(m) > 1 else (0.0, v[0])
    if a < 0:
        a, b = 0.0, float(np.average(v, weights=n))
    return float(a), float(max(b, 0.0))


def estimate_noise(imgs: list[np.ndarray]) -> list[tuple[float, float]]:
    per = [noise_blocks(im) for im in imgs]
    return [fit_noise(np.concatenate([p[c][0] for p in per]), np.concatenate([p[c][1] for p in per]))
            for c in range(3)]


def sharpness(gray: np.ndarray) -> float:
    """Gradient drop from one extra sigma-1 blur, on the strongest 2 % of edges; falls as the image
    softens, and barely depends on how much the scene is in focus overall."""
    def grad(a):
        return np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))

    g, gb = grad(gray), grad(cv2.GaussianBlur(gray, (0, 0), 1.0))
    sel = g >= np.quantile(g, 0.98)
    return float(g[sel].mean() / max(gb[sel].mean(), 1e-6))


def soften(img: np.ndarray, t: float) -> np.ndarray:
    """t > 0: Gaussian blur of sigma t (optics). t < 0: unsharp mask of amount -t, radius 1 — the
    sharpening a camera ISP applies, which leaves real frames crisper than FLUX renders."""
    if t > 0:
        return cv2.GaussianBlur(img, (0, 0), t)
    if t < 0:
        return img - t * (img - cv2.GaussianBlur(img, (0, 0), 1.0))
    return img


def match_sharpness(gray: np.ndarray, target: float) -> float:
    """`soften` parameter that brings `gray` to `target` sharpness; sharpness falls as t grows."""
    lo, hi = (0.0, 4.0) if sharpness(gray) > target else (-4.0, 0.0)
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sharpness(soften(gray, mid)) > target else (lo, mid)
    return (lo + hi) / 2


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def distortion_map(size: tuple[int, int], K: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """remap() maps that turn a pinhole image into the camera's distorted raw image. The pinhole
    image is taken `s` <= 1 times the focal length (a little wider), so every distorted pixel,
    corners included, lands inside it."""
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    und = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], -1)[:, None], K, D, P=K).reshape(h, w, 2)
    cx, cy = K[0, 2], K[1, 2]
    du, dv = und[..., 0] - cx, und[..., 1] - cy
    s = min(1.0, cx / max(-du.min(), 1e-6), (w - 1 - cx) / max(du.max(), 1e-6),
            cy / max(-dv.min(), 1e-6), (h - 1 - cy) / max(dv.max(), 1e-6))
    return (cx + s * du).astype(np.float32), (cy + s * dv).astype(np.float32)


def _encode(img: np.ndarray, jpeg: dict | None) -> bytes:
    buf = io.BytesIO()
    if jpeg:
        Image.fromarray(img).save(buf, "JPEG", qtables=jpeg["qtables"], subsampling=jpeg["subsampling"])
    else:
        Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def _decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def degrade(clean: np.ndarray, prof: dict, maps, seed: int) -> tuple[bytes, dict]:
    """Pinhole RGB uint8 -> encoded image bytes that look captured by the profiled camera."""
    img = cv2.remap(clean, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if maps else clean
    t = match_sharpness(_gray(img), prof["sharpness"])
    base = soften(img.astype(np.float32), t)
    white = np.random.default_rng(seed).standard_normal(base.shape).astype(np.float32)
    target = prof["noise"]
    ycc = to_ycc(base)
    # ponytail: white noise; demosaic grain is ~1-2 px correlated — correlate it if crops look off
    std = np.stack([np.sqrt(np.maximum(a * ycc[..., 0] + b, 0)) for a, b in target], -1)
    # JPEG eats part of the noise and the render's own (sharpened) texture already reads as some:
    # bisect a per-channel gain on the re-measured output. Gain 0 when that floor is above target.
    mu = float(ycc[..., 0].mean())
    want = np.array([a * mu + b for a, b in target])
    lo, hi = np.zeros(3, np.float32), np.full(3, 4.0, np.float32)
    for _ in range(8):
        gain = (lo + hi) / 2
        data = _encode(np.clip(from_ycc(ycc + white * std * gain), 0, 255).round().astype(np.uint8), prof["jpeg"])
        got = np.array([a * mu + b for a, b in estimate_noise([_decode(data)])])
        hi, lo = np.where(got > want, gain, hi), np.where(got > want, lo, gain)
    return data, {"soften": round(t, 3), "noise_gain": [round(float(g), 3) for g in gain]}


def camera_from_sample(path: str, size: tuple[int, int], hfov: float | None) -> tuple[np.ndarray, np.ndarray, str]:
    """(K, D, source). A session frame <s>/cameras/<cam>_camera_raw/<stem>.jpg has the calibrated
    K + D of that raw (distorted) image at <s>/cameras/<cam>_camera_info/<stem>.csv."""
    raw_dir = os.path.dirname(os.path.abspath(path))
    info = os.path.join(raw_dir[: -len("_camera_raw")] + "_camera_info",
                        os.path.splitext(os.path.basename(path))[0] + ".csv")
    if raw_dir.endswith("_camera_raw") and os.path.isfile(info):
        with open(info) as f:
            row = next(csv.DictReader(f))
        if row["distortion_model"] != "plumb_bob":
            raise SystemExit(f"ERROR: {info}: distortion model {row['distortion_model']} not supported")
        if (int(row["width"]), int(row["height"])) != size:
            raise SystemExit(f"ERROR: {info} is {row['width']}x{row['height']}, the image is {size[0]}x{size[1]}")
        K = np.array([float(row[f"k{i}"]) for i in range(9)]).reshape(3, 3)
        return K, np.array([float(row[f"d{i}"]) for i in range(5)]), "camera_info"
    w, h = size
    f35 = Image.open(path).getexif().get_ifd(0x8769).get(0xA405)  # FocalLengthIn35mmFilm
    if hfov:
        f, src = w / 2 / math.tan(math.radians(hfov) / 2), "hfov"
    elif f35:
        f, src = float(f35) * math.hypot(w, h) / math.hypot(36, 24), "exif"
    else:
        raise SystemExit(f"ERROR: {path} has no camera_info and no EXIF focal length; pass --hfov")
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.zeros(5), src


def build_profile(paths: list[str], hfov: float | None) -> dict:
    """Camera look of the samples; all must come from one camera (same size)."""
    paths = paths[:: max(1, math.ceil(len(paths) / MAX_SAMPLES))]
    imgs, used = [], []
    for p in paths:
        try:
            imgs.append(np.asarray(Image.open(p).convert("RGB")))
            used.append(p)
        except OSError as e:  # recorded sessions can end on a truncated JPEG
            print(f"WARNING: skipping unreadable sample {p}: {e}", flush=True)
    if not imgs:
        raise SystemExit("ERROR: no readable sample image")
    size = imgs[0].shape[1], imgs[0].shape[0]
    if any((im.shape[1], im.shape[0]) != size for im in imgs):
        raise SystemExit("ERROR: sample images differ in size; give samples from one camera")
    K, D, src = camera_from_sample(used[0], size, hfov)
    first = Image.open(used[0])
    jpeg = ({"qtables": [list(first.quantization[k]) for k in sorted(first.quantization)],
             "subsampling": JpegImagePlugin.get_sampling(first)} if first.format == "JPEG" else None)
    return {"samples": [os.path.abspath(p) for p in used], "size": list(size), "camera": src,
            "K": K.tolist(), "D": D.tolist(),
            "hfov_deg": round(math.degrees(2 * math.atan(size[0] / 2 / K[0, 0])), 2),
            "noise": [list(ab) for ab in estimate_noise(imgs)],
            "sharpness": float(np.median([sharpness(_gray(im)) for im in imgs])), "jpeg": jpeg}


def load_flux(model: str):
    import torch
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(model, dtype=torch.bfloat16)
    # fp8 weight storage (bf16 compute): the 12B transformer is 24 GB in bf16, a 24 GB card's whole memory
    pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    return pipe


SETTINGS = ("prompt", "variations", "seed", "model", "steps")


def plan(cfg: dict, n: int) -> list[dict]:
    """Per image: seed, variation (axis -> value) and full prompt. All combinations are shuffled
    by the seed and cycled, so every n that is a multiple of their count is balanced."""
    axes = cfg.get("variations") or {}
    combos = list(itertools.product(*axes.values()))
    np.random.default_rng(cfg["seed"]).shuffle(combos)
    out = []
    for i in range(n):
        var = dict(zip(axes, combos[i % len(combos)]))
        prompt = ", ".join(p for p in [" ".join(cfg["prompt"].split()), *var.values()] if p)
        out.append({"file": f"{i:05d}", "seed": cfg["seed"] + i, "variation": var, "prompt": prompt})
    return out


def run(cfg: dict, samples: list[str], n: int, out: str) -> None:
    prof = build_profile(samples, cfg.get("hfov"))
    images = plan(cfg, n)
    meta = {**{k: cfg.get(k) for k in SETTINGS}, "profile": prof, "images": images}
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "generation.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        changed = [k for k in SETTINGS if old.get(k) != meta[k]]
        changed += ["sample"] if old["profile"]["samples"] != prof["samples"] else []
        if changed:  # its images were rendered for another plan: mixing would mislabel their variation
            raise SystemExit(f"ERROR: {out} was generated with different {', '.join(changed)}; set a new "
                             f"`name` in the config, or delete {out} to regenerate it")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    n_combo = math.prod(len(v) for v in (cfg.get("variations") or {}).values())
    print(f"{n} images, {n_combo} variation combinations"
          + ("" if n % n_combo == 0 else f" (n not a multiple: {n % n_combo} combinations get one extra)"), flush=True)
    w, h = prof["size"]
    noise = ", ".join(f"{math.sqrt(a * 128 + b):.2f}" for a, b in prof["noise"])
    print(f"profile: {w}x{h}, hfov {prof['hfov_deg']} deg ({prof['camera']}), D {np.round(prof['D'], 4).tolist()}, "
          f"noise sigma@Y128 YCbCr {noise}, sharpness {prof['sharpness']:.3f}, "
          f"jpeg {'sample tables' if prof['jpeg'] else 'none (png)'}", flush=True)

    todo = [im for im in images if not glob.glob(os.path.join(out, im["file"] + ".*"))]
    if not todo:
        print(f"{out}: all {n} images exist", flush=True)
        return
    import torch

    K, D = np.array(prof["K"]), np.array(prof["D"])
    maps = distortion_map((w, h), K, D) if np.any(D) else None
    gw, gh = -(-w // 16) * 16, -(-h // 16) * 16  # FLUX latents need multiples of 16
    ext = ".jpg" if prof["jpeg"] else ".png"
    pipe = load_flux(cfg["model"])
    t0 = time.time()
    for k, im in enumerate(todo):
        img = pipe(im["prompt"], height=gh, width=gw, num_inference_steps=cfg["steps"], guidance_scale=0.0,
                   max_sequence_length=256, generator=torch.Generator("cpu").manual_seed(im["seed"])).images[0]
        x0, y0 = (gw - w) // 2, (gh - h) // 2
        clean = np.asarray(img.convert("RGB"))[y0: y0 + h, x0: x0 + w]
        data, info = degrade(np.ascontiguousarray(clean), prof, maps, im["seed"])
        tmp = os.path.join(out, f".{im['file']}{ext}")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, os.path.join(out, im["file"] + ext))  # a crash never leaves a half image
        print(f"{out}: {k + 1}/{len(todo)} ({time.time() - t0:.0f}s) {im['variation']} {info}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/synth.yaml")
    ap.add_argument("--sample", nargs="+", help="image(s) of the target camera, instead of the config's "
                    "`sample` glob; >16 are thinned evenly")
    ap.add_argument("--n", type=int, help="instead of the config's n")
    ap.add_argument("--out", help="default data/synthetic/<name>")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    samples = a.sample or sorted(glob.glob(os.path.expanduser(cfg["sample"])))
    if not samples:
        raise SystemExit(f"ERROR: no sample image matches {cfg['sample']}")
    run(cfg, samples, a.n or cfg["n"], a.out or os.path.join("data", "synthetic", cfg["name"]))


if __name__ == "__main__":
    main()
