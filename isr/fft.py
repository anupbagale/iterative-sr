"""Closed-form FFT solution of the super-resolution data sub-problem.

Half-quadratic-splitting (HQS) style solvers repeatedly solve

    x* = argmin_x ||y - A x||^2 + alpha ||x - z||^2,     A = D_s K,

which has a closed form under circular boundary conditions
(Zhao et al., "Fast single image super-resolution using a new analytical
solution for l2-l2 problems", IEEE TIP 2016). The same routine is used by the
classical TV/PnP solvers (NumPy) and by the unrolled network (PyTorch).
"""

from __future__ import annotations

import numpy as np

__all__ = ["psf2otf", "DataStepFFT", "circular_A", "pad_lr", "crop_hr"]


def psf2otf(kernel: np.ndarray, shape: tuple[int, int], scale: int) -> np.ndarray:
    """OTF of the blur such that ``A x = (ifft(otf * fft(x)))[::s, ::s]``.

    It folds in the anchor and sampling offset used by
    :class:`isr.degradation.Degradation`, so both operators sample the same
    pixels (with circular instead of reflective boundaries).
    """
    kh, kw = kernel.shape
    H, W = shape
    o = (scale - 1) // 2
    ay, ax = (kh - 1) // 2, (kw - 1) // 2
    iy = (ay - o - np.arange(kh)) % H
    ix = (ax - o - np.arange(kw)) % W
    h = np.zeros((H, W), dtype=np.float64)
    np.add.at(h, (iy[:, None], ix[None, :]), kernel.astype(np.float64))
    return np.fft.fft2(h)


def _block_mean(a: np.ndarray, s: int) -> np.ndarray:
    """Average the ``s x s`` grid of distinct frequency blocks: (H,W,..)->(H/s,W/s,..)."""
    H, W = a.shape[:2]
    h, w = H // s, W // s
    return a.reshape((s, h, s, w) + a.shape[2:]).mean(axis=(0, 2))


def circular_A(x: np.ndarray, kernel: np.ndarray, scale: int) -> np.ndarray:
    """Forward operator with circular boundaries (reference for tests)."""
    otf = psf2otf(kernel, x.shape[:2], scale)
    if x.ndim == 3:
        otf = otf[..., None]
    z = np.real(np.fft.ifft2(otf * np.fft.fft2(x, axes=(0, 1)), axes=(0, 1)))
    return z[::scale, ::scale].astype(np.float32)


class DataStepFFT:
    """Pre-computes FFT quantities for a fixed LR image ``y`` and kernel."""

    def __init__(self, y: np.ndarray, kernel: np.ndarray, scale: int):
        self.s = scale
        self.squeeze = y.ndim == 2
        y = y[..., None] if self.squeeze else y
        h, w, c = y.shape
        H, W = h * scale, w * scale
        self.shape = (H, W, c)
        FB = psf2otf(kernel, (H, W), scale)[..., None]
        self.FB = FB
        self.FBC = np.conj(FB)
        self.F2B_mean = _block_mean(np.abs(FB) ** 2, scale)
        up = np.zeros((H, W, c))
        up[::scale, ::scale] = y
        self.FBFy = self.FBC * np.fft.fft2(up, axes=(0, 1))

    def __call__(self, z: np.ndarray, alpha: float) -> np.ndarray:
        """Return ``argmin ||y - A x||^2 + alpha ||x - z||^2``."""
        z = z[..., None] if self.squeeze else z
        s = self.s
        FR = self.FBFy + alpha * np.fft.fft2(z, axes=(0, 1))
        FBR = _block_mean(self.FB * FR, s)
        invWBR = FBR / (self.F2B_mean + alpha)
        FX = (FR - self.FBC * np.tile(invWBR, (s, s, 1))) / alpha
        x = np.real(np.fft.ifft2(FX, axes=(0, 1))).astype(np.float32)
        return x[..., 0] if self.squeeze else x


def pad_lr(y: np.ndarray, p: int) -> np.ndarray:
    """Reflect-pad an LR image so circular FFT solvers don't wrap edges."""
    if p <= 0:
        return y
    pw = ((p, p), (p, p)) + ((0, 0),) * (y.ndim - 2)
    return np.pad(y, pw, mode="symmetric")


def crop_hr(x: np.ndarray, p: int, scale: int) -> np.ndarray:
    if p <= 0:
        return x
    q = p * scale
    return x[q:-q, q:-q]
