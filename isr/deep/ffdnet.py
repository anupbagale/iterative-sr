"""A compact FFDNet-style Gaussian denoiser (Zhang, Zuo & Zhang, TIP 2018).

It takes the noise level as an extra input map, so one network covers a
continuous range of noise levels. That is exactly what plug-and-play
solvers need, because the prior strength changes every iteration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import to_image, to_tensor

__all__ = ["FFDNet", "load_ffdnet_denoiser"]

DEFAULT_CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "ffdnet.pt"


class FFDNet(nn.Module):
    def __init__(self, channels: int = 64, layers: int = 10):
        super().__init__()
        body = [nn.Conv2d(13, channels, 3, padding=1), nn.ReLU(True)]
        for _ in range(layers - 2):
            body += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(True)]
        body += [nn.Conv2d(channels, 12, 3, padding=1)]
        self.body = nn.Sequential(*body)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) noisy image, sigma: (B,) noise std in [0,1]."""
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        d = F.pixel_unshuffle(xp, 2)
        nmap = sigma.view(-1, 1, 1, 1).expand(-1, 1, *d.shape[-2:])
        noise = F.pixel_shuffle(self.body(torch.cat([d, nmap], 1)), 2)
        return (xp - noise)[..., :h, :w]


def load_ffdnet_denoiser(path: str | Path = DEFAULT_CKPT, device: str = "cpu"):
    """Return a NumPy denoiser ``d(x, sigma)`` backed by a trained FFDNet."""
    ck = torch.load(path, map_location=device, weights_only=False)
    net = FFDNet(**ck["config"]["model_kw"]).to(device).eval()
    net.load_state_dict(ck["model"])

    @torch.no_grad()
    def d(x: np.ndarray, sigma: float) -> np.ndarray:
        gray = x.ndim == 2
        xi = np.repeat(x[..., None], 3, -1) if gray else x
        t = to_tensor(xi, device)
        out = to_image(net(t, torch.tensor([sigma], device=device)))
        return (out.mean(-1) if gray else out).astype(np.float32)

    return d
