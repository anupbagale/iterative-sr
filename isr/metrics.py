"""PSNR / SSIM computed the way SR papers report them.

Both metrics are computed on the luma (Y) channel after shaving ``scale``
pixels from every border, on images quantised to 8 bits.
"""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

from .io import rgb2y

__all__ = ["psnr", "ssim", "evaluate"]


def _prep(img: np.ndarray, shave: int, y_only: bool) -> np.ndarray:
    img = np.round(np.clip(img, 0, 1) * 255.0) / 255.0  # quantise like a saved PNG
    if y_only:
        img = rgb2y(img)
    if shave:
        img = img[shave:-shave, shave:-shave]
    return img.astype(np.float64)


def psnr(sr: np.ndarray, hr: np.ndarray, shave: int = 0, y_only: bool = True) -> float:
    a, b = _prep(sr, shave, y_only), _prep(hr, shave, y_only)
    mse = np.mean((a - b) ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(sr: np.ndarray, hr: np.ndarray, shave: int = 0, y_only: bool = True) -> float:
    a, b = _prep(sr, shave, y_only), _prep(hr, shave, y_only)
    kw = dict(data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    if a.ndim == 3:
        kw["channel_axis"] = -1
    return float(structural_similarity(a, b, **kw))


def evaluate(sr: np.ndarray, hr: np.ndarray, scale: int) -> dict[str, float]:
    return {"psnr": psnr(sr, hr, scale), "ssim": ssim(sr, hr, scale)}


_LPIPS = None


def lpips(sr: np.ndarray, hr: np.ndarray, shave: int = 0) -> float:
    """LPIPS (AlexNet) perceptual distance; lower is better.

    Optional: needs ``pip install lpips`` and network access the first time
    (torchvision downloads the AlexNet weights).
    """
    global _LPIPS
    import torch

    if _LPIPS is None:
        import lpips as _lp

        _LPIPS = _lp.LPIPS(net="alex", verbose=False).eval()

    def t(a):
        if shave:
            a = a[shave:-shave, shave:-shave]
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, -1)
        return torch.from_numpy(np.clip(a, 0, 1).transpose(2, 0, 1).copy())[None].float() * 2 - 1

    with torch.no_grad():
        return float(_LPIPS(t(sr), t(hr)).item())
