"""Image formation model used throughout the project.

A low-resolution (LR) image ``y`` is produced from a high-resolution (HR)
image ``x`` by

    y = D_s (k * x) + n

where ``k`` is a blur kernel, ``D_s`` keeps every ``s``-th pixel and ``n`` is
white Gaussian noise. Every iterative method in this repository needs the
forward operator ``A = D_s K`` and its adjoint ``A^T = K^T U_s`` (``U_s``
inserts zeros), so both are implemented here.

Sampling convention
-------------------
LR pixel ``i`` is centred on HR coordinate ``s*i + (s-1)/2``. This is the same
"pixel-centre" alignment that ``cv2.resize`` and MATLAB ``imresize`` use, so a
plain bicubic upscale of ``y`` is already aligned with ``x``. For an even
scale factor the centre falls between two HR pixels, so kernels for even
scales have an even number of taps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = [
    "bicubic_kernel",
    "gaussian_kernel",
    "make_kernel",
    "Degradation",
]


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
def _cubic(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys cubic convolution kernel (a=-0.5 is what MATLAB/OpenCV use)."""
    ax = np.abs(x)
    ax2, ax3 = ax**2, ax**3
    return np.where(
        ax <= 1,
        (a + 2) * ax3 - (a + 3) * ax2 + 1,
        np.where(ax < 2, a * ax3 - 5 * a * ax2 + 8 * a * ax - 4 * a, 0.0),
    )


def _taps(scale: int, size: int) -> np.ndarray:
    """Tap offsets (in HR pixels) relative to the kernel centre."""
    if size % 2 != scale % 2:
        raise ValueError("kernel size must have the same parity as the scale")
    return np.arange(size) - (size - 1) / 2.0


def bicubic_kernel(scale: int) -> np.ndarray:
    """Anti-aliased bicubic downsampling kernel (as in MATLAB ``imresize``)."""
    size = 4 * scale + (scale % 2)  # cubic support is +-2s; extra tap is ~0
    k1 = _cubic(_taps(scale, size) / scale)
    k1 /= k1.sum()
    return np.outer(k1, k1).astype(np.float32)


def gaussian_kernel(scale: int, sigma: float, size: int | None = None) -> np.ndarray:
    """Isotropic Gaussian blur kernel with ``sigma`` in HR pixels."""
    if size is None:
        size = int(2 * np.ceil(3 * sigma)) + 1
        if size % 2 != scale % 2:
            size += 1
    t = _taps(scale, size)
    k1 = np.exp(-(t**2) / (2 * sigma**2))
    k1 /= k1.sum()
    return np.outer(k1, k1).astype(np.float32)


def make_kernel(scale: int, kind: str = "bicubic", sigma: float | None = None) -> np.ndarray:
    if kind == "bicubic":
        return bicubic_kernel(scale)
    if kind == "gaussian":
        if sigma is None:
            sigma = 0.4 * scale + 0.2  # a common "moderate blur" default
        return gaussian_kernel(scale, sigma)
    raise ValueError(f"unknown kernel kind {kind!r}")


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------
_BORDERS = {
    "reflect": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
    "zero": cv2.BORDER_CONSTANT,
}


@dataclass
class Degradation:
    """Linear forward model ``A = D_s K`` with an explicit adjoint.

    Images are float32 arrays in ``[0, 1]`` of shape ``(H, W)`` or
    ``(H, W, C)``. HR sizes must be multiples of ``scale`` (see
    :func:`isr.io.modcrop`).

    ``border='zero'`` gives an exact adjoint (useful for tests);
    ``'reflect'`` (default) is the realistic choice and makes the adjoint
    exact everywhere except within one kernel radius of the image border.
    """

    scale: int = 4
    kernel: np.ndarray | None = None
    noise_sigma: float = 0.0  # in [0, 1] intensity units
    border: str = "reflect"
    _k: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kernel is None:
            self.kernel = bicubic_kernel(self.scale)
        self._k = np.asarray(self.kernel, dtype=np.float32)
        kh, kw = self._k.shape
        if kh % 2 != self.scale % 2 or kw % 2 != self.scale % 2:
            raise ValueError(
                "kernel size parity must match the scale "
                "(even scale -> even kernel) for centre-aligned sampling"
            )
        self._anchor = ((kw - 1) // 2, (kh - 1) // 2)  # cv2 wants (x, y)
        self._offset = (self.scale - 1) // 2
        # adjoint = correlation with the flipped kernel and mirrored anchor
        self._kf = np.ascontiguousarray(self._k[::-1, ::-1])
        self._anchor_f = (kw - 1 - self._anchor[0], kh - 1 - self._anchor[1])
        self._bt = _BORDERS[self.border]

    # -- building blocks ---------------------------------------------------
    @property
    def offset(self) -> int:
        return self._offset

    def blur(self, x: np.ndarray) -> np.ndarray:
        return cv2.filter2D(x, cv2.CV_32F, self._k, anchor=self._anchor, borderType=self._bt)

    def blur_T(self, x: np.ndarray) -> np.ndarray:
        return cv2.filter2D(x, cv2.CV_32F, self._kf, anchor=self._anchor_f, borderType=self._bt)

    def down(self, x: np.ndarray) -> np.ndarray:
        o, s = self._offset, self.scale
        return np.ascontiguousarray(x[o::s, o::s])

    def up_zeros(self, y: np.ndarray, hr_shape: tuple[int, ...]) -> np.ndarray:
        o, s = self._offset, self.scale
        z = np.zeros(hr_shape, dtype=np.float32)
        z[o::s, o::s] = y
        return z

    # -- operator ----------------------------------------------------------
    def A(self, x: np.ndarray) -> np.ndarray:
        """Forward model without noise: ``D_s (k * x)``."""
        return self.down(self.blur(np.asarray(x, dtype=np.float32)))

    def AT(self, y: np.ndarray, hr_shape: tuple[int, ...] | None = None) -> np.ndarray:
        """Adjoint ``K^T U_s y``."""
        if hr_shape is None:
            hr_shape = (y.shape[0] * self.scale, y.shape[1] * self.scale) + y.shape[2:]
        return self.blur_T(self.up_zeros(np.asarray(y, dtype=np.float32), hr_shape))

    def __call__(self, x: np.ndarray, rng: np.random.Generator | int | None = None) -> np.ndarray:
        """Simulate an LR observation (blur, decimate, add noise)."""
        y = self.A(x)
        if self.noise_sigma > 0:
            rng = np.random.default_rng(rng)
            y = y + rng.normal(0.0, self.noise_sigma, y.shape).astype(np.float32)
        return y

    def norm_sq(self, iters: int = 30, shape: tuple[int, int] = (64, 64)) -> float:
        """Estimate ``||A||^2`` (largest eigenvalue of ``A^T A``) by power iteration."""
        rng = np.random.default_rng(0)
        hr = (shape[0] * self.scale, shape[1] * self.scale)
        v = rng.standard_normal(hr).astype(np.float32)
        lam = 0.0
        for _ in range(iters):
            v /= np.linalg.norm(v) + 1e-12
            w = self.AT(self.A(v), hr)
            lam = float(np.vdot(v, w))
            v = w
        return lam
