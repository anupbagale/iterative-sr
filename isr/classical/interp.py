"""Non-iterative interpolation baselines."""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["upscale", "nearest", "bilinear", "bicubic", "lanczos"]

_MODES = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def upscale(y: np.ndarray, scale: int, mode: str = "bicubic") -> np.ndarray:
    h, w = y.shape[:2]
    out = cv2.resize(y.astype(np.float32), (w * scale, h * scale), interpolation=_MODES[mode])
    return out


def nearest(y, scale, **_):
    return upscale(y, scale, "nearest")


def bilinear(y, scale, **_):
    return upscale(y, scale, "bilinear")


def bicubic(y, scale, **_):
    return np.clip(upscale(y, scale, "bicubic"), 0, 1)


def lanczos(y, scale, **_):
    return np.clip(upscale(y, scale, "lanczos"), 0, 1)
