#!/usr/bin/env python
"""Functional env check: CUDA works on this GPU, numpy honours SAM3's pin, SAM3 + deps import.

With --ckpt, also builds the SAM3 image model and runs one text prompt on a blank image.
"""

from __future__ import annotations

import argparse
import sys

failed = False


def check(label, fn):
    global failed
    try:
        print(f"  {label:<10} {fn()}")
    except Exception as e:  # report every check, then fail once
        failed = True
        print(f"  {label:<10} FAIL: {type(e).__name__}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="also run the SAM3 image model from this checkpoint")
    a = ap.parse_args()

    import torch

    def _cuda():
        # a real kernel, not is_available(): a torch without sm_120 kernels only fails here
        x = torch.ones(8, device="cuda") * 2
        assert float(x.sum()) == 16.0
        return f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}"

    def _numpy():
        import numpy as np

        if int(np.__version__.split(".")[0]) >= 2:
            raise RuntimeError(f"numpy {np.__version__} violates SAM3's <2 pin")
        return np.__version__

    def _deps():
        import cv2, pycocotools, scipy, yaml  # noqa: F401

        return f"cv2 {cv2.__version__}, scipy {scipy.__version__}"

    def _sam3():
        import sam3
        from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401

        return sam3.__file__

    def _pkg():
        import micropilot_2d_annotator.cli  # noqa: F401

        return "OK"

    check("cuda", _cuda)
    check("numpy", _numpy)
    check("deps", _deps)
    check("sam3", _sam3)
    check("package", _pkg)

    def _diffusers():
        import diffusers
        from diffusers import FluxPipeline  # noqa: F401

        return diffusers.__version__

    check("diffusers", _diffusers)

    if a.ckpt:
        def _infer():
            from PIL import Image
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            model = build_sam3_image_model(checkpoint_path=a.ckpt, load_from_HF=False)
            proc = Sam3Processor(model)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = proc.set_text_prompt(prompt="car", state=proc.set_image(Image.new("RGB", (640, 480))))
            return f"image model ran, {len(out['scores'])} dets on a blank image"

        check("sam3 run", _infer)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
