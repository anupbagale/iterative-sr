"""Projection Onto Convex Sets (Stark & Oskoui, 1989; Patti et al., 1997).

Each LR pixel ``i`` defines a convex "data consistency" set

    C_i = { x : |a_i . x - y_i| <= delta }

where ``a_i`` is the i-th row of ``A`` (the blur footprint of that pixel) and
``delta`` bounds the noise. The amplitude set ``C_amp = {0 <= x <= 1}`` is
added as well. POCS cycles through the projections onto these sets; any
fixed point lies in their intersection.

Projecting pixel by pixel in Python would be slow, but two LR pixels whose
footprints do not overlap can be projected at the same time *exactly*. With
a kernel of ``K`` taps, pixels whose indices agree modulo ``P = ceil(K / s)``
have disjoint footprints, so one sweep is ``P*P`` exact vectorised
block projections. That is still the sequential POCS algorithm, just
reordered.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..degradation import Degradation
from .interp import upscale

__all__ = ["pocs"]


def pocs(
    y: np.ndarray,
    op: Degradation,
    iters: int = 10,
    delta: float = 0.5 / 255,
    relax: float = 1.0,
    x0: np.ndarray | None = None,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Run ``iters`` full sweeps of block-sequential POCS.

    ``relax`` in (0, 2) gives relaxed projections (1 = plain projection).
    """
    s = op.scale
    x = upscale(y, s, "bicubic") if x0 is None else x0.astype(np.float32).copy()
    hr_shape = x.shape
    K = max(op.kernel.shape)
    P = int(np.ceil(K / s))
    a_norm2 = float((op.kernel**2).sum())
    h, w = y.shape[:2]
    rows = np.arange(h)[:, None] % P
    cols = np.arange(w)[None, :] % P

    for it in range(iters):
        for pi in range(P):
            for pj in range(P):
                mask = ((rows == pi) & (cols == pj)).astype(np.float32)
                if y.ndim == 3:
                    mask = mask[..., None]
                r = y - op.A(x)
                # soft dead-zone: only the part of the residual outside [-delta, delta]
                corr = np.sign(r) * np.maximum(np.abs(r) - delta, 0.0) * mask
                x += relax * op.AT(corr, hr_shape) / a_norm2
        np.clip(x, 0.0, 1.0, out=x)  # projection onto the amplitude set
        if callback is not None:
            callback(it, x)
    return x
