"""Gaussian denoisers used as image priors by the plug-and-play solver.

A denoiser is any callable ``d(x, sigma) -> x_hat`` where ``sigma`` is the
noise standard deviation in [0, 1] units. Plug-and-play methods only ever
talk to the prior through such a denoiser, so any of these can be swapped
in.
"""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

__all__ = ["Denoiser", "tv_denoiser", "nlm_denoiser", "bm3d_denoiser", "get_denoiser"]


class Denoiser(Protocol):
    def __call__(self, x: np.ndarray, sigma: float) -> np.ndarray: ...


def tv_denoiser(weight_scale: float = 1.0) -> Denoiser:
    """Proximal operator of total variation (Chambolle's algorithm).

    Solves ``argmin_z 0.5 ||z - x||^2 + tau TV(z)`` with ``tau`` proportional
    to ``sigma``.
    """
    from skimage.restoration import denoise_tv_chambolle

    def d(x: np.ndarray, sigma: float) -> np.ndarray:
        ch = -1 if x.ndim == 3 else None
        return denoise_tv_chambolle(x, weight=weight_scale * sigma, channel_axis=ch).astype(np.float32)

    return d


def nlm_denoiser(h_scale: float = 1.0) -> Denoiser:
    """Non-local means (Buades et al., 2005) via OpenCV."""

    def d(x: np.ndarray, sigma: float) -> np.ndarray:
        u8 = np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
        h = max(1.0, h_scale * sigma * 255)
        if x.ndim == 3:
            out = cv2.fastNlMeansDenoisingColored(u8, None, h, h, 5, 15)
        else:
            out = cv2.fastNlMeansDenoising(u8, None, h, 5, 15)
        # keep sub-quantisation detail that the uint8 round trip removed
        return (x + (out.astype(np.float32) / 255 - u8.astype(np.float32) / 255)).astype(np.float32)

    return d


def bm3d_denoiser() -> Denoiser:
    """BM3D (Dabov et al., 2007). Needs ``pip install bm3d``; slow."""
    import bm3d

    def d(x: np.ndarray, sigma: float) -> np.ndarray:
        if x.ndim == 3:
            return bm3d.bm3d_rgb(x, sigma).astype(np.float32)
        return bm3d.bm3d(x, sigma).astype(np.float32)

    return d


def get_denoiser(name: str, **kw) -> Denoiser:
    name = name.lower()
    if name == "tv":
        return tv_denoiser(**kw)
    if name == "nlm":
        return nlm_denoiser(**kw)
    if name == "bm3d":
        return bm3d_denoiser(**kw)
    if name in {"ffdnet", "learned"}:
        from .deep.ffdnet import load_ffdnet_denoiser

        return load_ffdnet_denoiser(**kw)
    raise ValueError(f"unknown denoiser {name!r}")
