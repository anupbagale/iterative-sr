"""Learned super-resolution models (PyTorch).

Use :func:`build_model` to create a model by name and :func:`load_checkpoint`
to restore one trained with ``scripts/train.py``. :func:`super_resolve`
runs any of them on a NumPy image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .common import count_params, to_image, to_tensor
from .diffusion import ResidualDiffusionSR
from .ffdnet import FFDNet
from .models import DBPN, PlainSR
from .usrnet import USRNet

__all__ = ["build_model", "load_checkpoint", "super_resolve", "count_params", "MODELS"]

MODELS = {
    "plain": PlainSR,
    "dbpn": DBPN,
    "usrnet": USRNet,
    "diffusion": ResidualDiffusionSR,
    "ffdnet": FFDNet,
}


def build_model(kind: str, **kw) -> torch.nn.Module:
    return MODELS[kind](**kw)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["kind"], **cfg["model_kw"]).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, cfg


@torch.no_grad()
def super_resolve(
    model: torch.nn.Module,
    kind: str,
    y: np.ndarray,
    scale: int = 4,
    kernel: np.ndarray | None = None,
    noise_sigma: float = 0.0,
    steps: int = 20,
    seed: int = 0,
    pad: int = 8,
) -> np.ndarray:
    """Run a trained model on an LR image (HWC float in [0, 1])."""
    gray = y.ndim == 2
    if gray:
        y = np.repeat(y[..., None], 3, -1)
    t = to_tensor(y, next(model.parameters()).device)
    if kind in {"plain", "dbpn"}:
        out = model(t)
    elif kind == "usrnet":
        from ..degradation import bicubic_kernel
        from ..fft import crop_hr, pad_lr
        from .data import pad_kernel

        k = bicubic_kernel(scale) if kernel is None else kernel
        k = pad_kernel(k, max(k.shape[0], 24 if scale % 2 == 0 else 25))
        t = to_tensor(pad_lr(y, pad), t.device)
        sig = torch.tensor([max(noise_sigma, 0.5 / 255)], device=t.device)
        out = model(t, torch.from_numpy(k)[None].float().to(t.device), scale, sig)
        out = to_tensor(crop_hr(to_image(out), pad, scale), t.device)
    elif kind == "diffusion":
        g = torch.Generator(device=t.device).manual_seed(seed)
        out = model.sample(t, steps=steps, generator=g)
    else:
        raise ValueError(kind)
    img = np.clip(to_image(out), 0, 1)
    return img.mean(-1) if gray else img
