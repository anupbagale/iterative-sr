"""Multi-frame super-resolution.

Several LR frames of the same scene, each shifted by a different sub-pixel
amount, sample the HR grid at different positions. Fusing them recovers
detail that no single frame contains (this is why burst photography works).

Observation model for frame k:

    y_k = A W_k x + n_k,      W_k = translation by d_k (HR pixels)

Pipeline:

1. :func:`simulate_burst` - synthesise frames from an HR image.
2. :func:`estimate_shifts` - sub-pixel registration (phase correlation + ECC).
3. Reconstruction:
   * :func:`shift_and_add` - place samples on the HR grid, fill by
     normalised convolution (fast, non-iterative baseline);
   * :func:`multiframe_ibp` - Irani-Peleg back-projection over all frames;
   * :func:`multiframe_btv` - robust L1 data term + bilateral total
     variation prior (Farsiu et al., IEEE TIP 2004), solved by
     (sub)gradient descent.
"""

from __future__ import annotations

from typing import Callable, Sequence

import cv2
import numpy as np

from ..degradation import Degradation
from .interp import upscale

__all__ = [
    "shift_image",
    "simulate_burst",
    "estimate_shifts",
    "shift_and_add",
    "multiframe_ibp",
    "multiframe_btv",
]


def shift_image(x: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate the content of ``x`` by ``(+dx, +dy)`` pixels."""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = x.shape[:2]
    return cv2.warpAffine(
        x, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101
    )


def simulate_burst(
    x: np.ndarray,
    op: Degradation,
    n_frames: int,
    max_shift: float | None = None,
    rng: np.random.Generator | int | None = None,
    quantize: bool = True,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return LR frames and their true HR shifts ``(n, 2)`` as ``(dx, dy)``.

    Frame 0 is the reference (zero shift). Other shifts are uniform in
    ``[-max_shift, max_shift]`` HR pixels (default: one LR pixel).
    """
    rng = np.random.default_rng(rng)
    if max_shift is None:
        max_shift = float(op.scale)
    shifts = rng.uniform(-max_shift, max_shift, size=(n_frames, 2))
    shifts[0] = 0.0
    frames = []
    for dx, dy in shifts:
        y = op(shift_image(x, dx, dy), rng)
        if quantize:
            y = np.round(np.clip(y, 0, 1) * 255) / 255
        frames.append(y.astype(np.float32))
    return frames, shifts


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def estimate_shifts(frames: Sequence[np.ndarray], scale: int, refine: bool = True) -> np.ndarray:
    """Register every frame to frame 0; returns ``(dx, dy)`` in HR pixels.

    A coarse estimate from phase correlation is refined with the ECC
    algorithm (Evangelidis & Psarakis, 2008) restricted to translations,
    which is markedly more accurate at sub-pixel level.
    """
    ref = _gray(frames[0]).astype(np.float32)
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_64F)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    out = np.zeros((len(frames), 2))
    for k in range(1, len(frames)):
        cur = _gray(frames[k]).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float64), cur.astype(np.float64), win)
        if refine:
            # ECC finds W such that cur(W p) ~ ref(p), i.e. W = translation by +d
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            try:
                _, M = cv2.findTransformECC(ref, cur, M, cv2.MOTION_TRANSLATION, crit, None, 5)
                dx, dy = float(M[0, 2]), float(M[1, 2])
            except cv2.error:
                pass  # keep the phase-correlation estimate
        out[k] = (dx * scale, dy * scale)
    return out


def shift_and_add(
    frames: Sequence[np.ndarray], shifts: np.ndarray, op: Degradation, sigma: float = 1.0
) -> np.ndarray:
    """Nearest-grid shift-and-add fused with normalised convolution."""
    s = op.scale
    h, w = frames[0].shape[:2]
    H, W = h * s, w * s
    acc = np.zeros((H, W) + frames[0].shape[2:], np.float64)
    cnt = np.zeros((H, W), np.float64)
    ii, jj = np.mgrid[0:h, 0:w]
    c = (s - 1) / 2.0  # LR pixel centre on the HR grid
    for y, (dx, dy) in zip(frames, shifts):
        # LR pixel (i, j) of frame k sees HR position s*i + c of the *shifted*
        # image, which is position s*i + c - d of the reference image.
        r = np.rint(s * ii + c - dy).astype(int)
        q = np.rint(s * jj + c - dx).astype(int)
        ok = (r >= 0) & (r < H) & (q >= 0) & (q < W)
        np.add.at(acc, (r[ok], q[ok]), y[ok])
        np.add.at(cnt, (r[ok], q[ok]), 1.0)
    g = lambda a: cv2.GaussianBlur(a, (0, 0), sigma * s / 2)
    num = g(acc.astype(np.float32))
    den = g(cnt.astype(np.float32))
    if num.ndim == 3:
        den = den[..., None]
    return np.clip(num / np.maximum(den, 1e-6), 0, 1).astype(np.float32)


def multiframe_ibp(
    frames: Sequence[np.ndarray],
    shifts: np.ndarray,
    op: Degradation,
    iters: int = 30,
    step: float = 1.0,
    x0: np.ndarray | None = None,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    s = op.scale
    x = upscale(frames[0], s, "bicubic") if x0 is None else x0.copy()
    n = len(frames)
    for it in range(iters):
        upd = np.zeros_like(x)
        for y, (dx, dy) in zip(frames, shifts):
            err = y - op.A(shift_image(x, dx, dy))
            upd += shift_image(upscale(err, s, "bicubic"), -dx, -dy)
        x = np.clip(x + step * upd / n, 0, 1)
        if callback is not None:
            callback(it, x)
    return x


def _btv_grad(x: np.ndarray, p: int, a: float) -> np.ndarray:
    g = np.zeros_like(x)
    for l in range(-p, p + 1):
        for m in range(0, p + 1):
            if m == 0 and l <= 0:
                continue  # each unordered offset pair once
            w = a ** (abs(l) + abs(m))
            d = np.sign(x - np.roll(x, (l, m), axis=(0, 1)))
            g += w * (d - np.roll(d, (-l, -m), axis=(0, 1)))
    return g


def multiframe_btv(
    frames: Sequence[np.ndarray],
    shifts: np.ndarray,
    op: Degradation,
    iters: int = 50,
    step: float = 1.0,
    lam: float = 0.1,
    p: int = 2,
    a: float = 0.7,
    x0: np.ndarray | None = None,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Robust multi-frame SR (L1 data term + bilateral TV), Farsiu et al. 2004."""
    s = op.scale
    x = shift_and_add(frames, shifts, op) if x0 is None else x0.copy()
    hr_shape = x.shape
    n = len(frames)
    for it in range(iters):
        g = np.zeros_like(x)
        for y, (dx, dy) in zip(frames, shifts):
            r = np.sign(op.A(shift_image(x, dx, dy)) - y)
            g += shift_image(op.AT(r, hr_shape), -dx, -dy)
        # s^2 makes the data (sub)gradient O(1) per HR pixel
        g = g * (s * s) / n + lam * _btv_grad(x, p, a)
        beta = step * (2.0 / 255) / (1 + 0.05 * it)  # diminishing step size
        x = np.clip(x - beta * g, 0, 1)
        if callback is not None:
            callback(it, x)
    return x
