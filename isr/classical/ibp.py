"""Iterative Back-Projection (Irani & Peleg, 1991).

Start from an initial guess and repeatedly

    1. simulate the LR image of the current estimate:      y_hat = A x
    2. compute the LR error:                               e = y - y_hat
    3. back-project the error onto the HR grid and add it: x <- x + lambda * P(e)

Two back-projection operators ``P`` are provided:

* ``"bicubic"`` - upsample the error with bicubic interpolation (the classic
  Irani-Peleg choice; fast to converge, not a true gradient step).
* ``"adjoint"`` - use the exact adjoint ``A^T``. IBP then becomes Landweber
  iteration, i.e. gradient descent on ``0.5 ||y - A x||^2``; the step is
  normalised by ``||A||^2`` so ``step=1`` is always stable.

IBP has no prior, so with noisy inputs it eventually fits the noise; stop
early (``iters``) or use the regularised solvers in :mod:`isr.classical.hqs`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..degradation import Degradation
from .interp import upscale

__all__ = ["ibp"]


def ibp(
    y: np.ndarray,
    op: Degradation,
    iters: int = 30,
    step: float = 1.0,
    backproject: str = "bicubic",
    x0: np.ndarray | None = None,
    clip: bool = True,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    s = op.scale
    x = upscale(y, s, "bicubic") if x0 is None else x0.astype(np.float32).copy()
    hr_shape = x.shape
    if backproject == "adjoint":
        lr_step = step / op.norm_sq()
    elif backproject != "bicubic":
        raise ValueError("backproject must be 'bicubic' or 'adjoint'")

    for it in range(iters):
        err = y - op.A(x)
        if backproject == "bicubic":
            x += step * upscale(err, s, "bicubic")
        else:
            x += lr_step * op.AT(err, hr_shape)
        if clip:
            np.clip(x, 0.0, 1.0, out=x)
        if callback is not None:
            callback(it, x)
    return x
