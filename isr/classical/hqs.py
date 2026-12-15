"""MAP super-resolution with half-quadratic splitting (HQS).

We minimise

    0.5 / sigma_n^2 * ||y - A x||^2 + lambda * Phi(x)

by introducing an auxiliary variable ``z`` and alternating

    x_k = argmin_x ||y - A x||^2 + alpha_k ||x - z_{k-1}||^2   (closed form, FFT)
    z_k = Denoise(x_k, sigma_k)                                (prior step)

with ``alpha_k = lambda * sigma_n^2 / sigma_k^2``. ``sigma_k`` decays
geometrically from a large value to roughly the noise level, which is the
continuation schedule of DPIR (Zhang et al., TPAMI 2021).

* ``Phi = TV``                -> classic TV-regularised SR (prior step = TV prox)
* ``Phi`` implicit in a denoiser -> Plug-and-Play SR (NLM, BM3D, or a CNN)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..degradation import Degradation
from ..denoisers import Denoiser, get_denoiser
from ..fft import DataStepFFT, crop_hr, pad_lr
from .interp import upscale

__all__ = ["hqs_schedule", "hqs_sr", "tv_sr", "pnp_sr"]


def hqs_schedule(
    iters: int, noise_sigma: float, scale: int, sigma_start: float = 49 / 255, lam: float = 0.23,
    sigma_end: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(alphas, sigmas)`` for each HQS iteration."""
    if sigma_end is None:
        sigma_end = max(scale / 255, noise_sigma)
    sigmas = np.geomspace(sigma_start, sigma_end, iters)
    sn = max(noise_sigma, 0.255 / 255)
    alphas = lam * sn**2 / sigmas**2
    return alphas, sigmas


def hqs_sr(
    y: np.ndarray,
    op: Degradation,
    denoiser: Denoiser,
    iters: int = 24,
    noise_sigma: float | None = None,
    lam: float = 0.23,
    sigma_start: float = 49 / 255,
    sigma_end: float | None = None,
    pad: int = 8,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    s = op.scale
    if noise_sigma is None:
        noise_sigma = op.noise_sigma
    yp = pad_lr(y, pad)
    data_step = DataStepFFT(yp, op.kernel, s)
    alphas, sigmas = hqs_schedule(iters, noise_sigma, s, sigma_start, lam, sigma_end)
    z = upscale(yp, s, "bicubic")
    x = z
    for it in range(iters):
        x = data_step(z, alphas[it])
        z = np.clip(denoiser(x, float(sigmas[it])), 0.0, 1.0)
        if callback is not None:
            callback(it, crop_hr(z, pad, s))
    return crop_hr(z, pad, s)


def tv_sr(y, op, iters: int = 24, weight_scale: float = 0.6, **kw) -> np.ndarray:
    """TV-regularised SR: HQS with the TV proximal operator as the prior step."""
    return hqs_sr(y, op, get_denoiser("tv", weight_scale=weight_scale), iters=iters, **kw)


def pnp_sr(y, op, denoiser: str | Denoiser = "nlm", iters: int = 24, denoiser_kw=None, **kw) -> np.ndarray:
    """Plug-and-play SR with any Gaussian denoiser."""
    if isinstance(denoiser, str):
        denoiser = get_denoiser(denoiser, **(denoiser_kw or {}))
    return hqs_sr(y, op, denoiser, iters=iters, **kw)
