"""Feed-forward and back-projection super-resolution networks.

* :class:`PlainSR` - a conventional single-pass CNN with sub-pixel
  upsampling (no feedback). Serves as the "non-iterative" deep baseline.
* :class:`DBPN` - Deep Back-Projection Network (Haris et al., CVPR 2018).
  Each up/down projection unit is one Irani-Peleg back-projection step with
  *learned* up- and down-sampling operators, so the network is IBP
  unrolled into layers. ``stages=1`` removes the feedback loops (ablation).

Both predict a residual on top of bicubic upsampling, which speeds up
training considerably on small compute budgets.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .common import bicubic_up

__all__ = ["PlainSR", "DBPN"]


def _proj_params(scale: int) -> tuple[int, int, int]:
    """(kernel, stride, padding) for exact x``scale`` (de)convolution, as in DBPN."""
    return {2: (6, 2, 2), 3: (7, 3, 2), 4: (8, 4, 2), 8: (12, 8, 2)}[scale]


class PlainSR(nn.Module):
    def __init__(self, scale: int = 4, channels: int = 48, blocks: int = 10):
        super().__init__()
        self.scale = scale
        layers = [nn.Conv2d(3, channels, 3, padding=1), nn.PReLU(channels)]
        for _ in range(blocks):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.PReLU(channels)]
        self.body = nn.Sequential(*layers)
        ups = []
        s = scale
        while s > 1:
            f = 3 if s == 3 else 2
            ups += [nn.Conv2d(channels, channels * f * f, 3, padding=1), nn.PixelShuffle(f), nn.PReLU(channels)]
            s //= f
        self.up = nn.Sequential(*ups)
        self.tail = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return bicubic_up(y, self.scale) + self.tail(self.up(self.body(y)))


class _Up(nn.Module):
    """Up-projection: H0 = up(L); e = down(H0) - L; H = H0 + up(e)."""

    def __init__(self, c: int, scale: int):
        super().__init__()
        k, s, p = _proj_params(scale)
        self.up1 = nn.Sequential(nn.ConvTranspose2d(c, c, k, s, p), nn.PReLU(c))
        self.down = nn.Sequential(nn.Conv2d(c, c, k, s, p), nn.PReLU(c))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(c, c, k, s, p), nn.PReLU(c))

    def forward(self, L):
        H0 = self.up1(L)
        e = self.down(H0) - L  # back-projection error in LR space
        return H0 + self.up2(e)


class _Down(nn.Module):
    """Down-projection: L0 = down(H); e = up(L0) - H; L = L0 + down(e)."""

    def __init__(self, c: int, scale: int):
        super().__init__()
        k, s, p = _proj_params(scale)
        self.down1 = nn.Sequential(nn.Conv2d(c, c, k, s, p), nn.PReLU(c))
        self.up = nn.Sequential(nn.ConvTranspose2d(c, c, k, s, p), nn.PReLU(c))
        self.down2 = nn.Sequential(nn.Conv2d(c, c, k, s, p), nn.PReLU(c))

    def forward(self, H):
        L0 = self.down1(H)
        e = self.up(L0) - H  # back-projection error in HR space
        return L0 + self.down2(e)


class DBPN(nn.Module):
    """Deep Back-Projection Network (the non-dense "DBPN-S/M" variant)."""

    def __init__(self, scale: int = 4, channels: int = 32, feat: int = 64, stages: int = 4):
        super().__init__()
        self.scale = scale
        self.head = nn.Sequential(
            nn.Conv2d(3, feat, 3, padding=1), nn.PReLU(feat),
            nn.Conv2d(feat, channels, 1), nn.PReLU(channels),
        )
        self.ups = nn.ModuleList([_Up(channels, scale) for _ in range(stages)])
        self.downs = nn.ModuleList([_Down(channels, scale) for _ in range(stages - 1)])
        self.tail = nn.Conv2d(channels * stages, 3, 3, padding=1)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        L = self.head(y)
        Hs = []
        for t, up in enumerate(self.ups):
            H = up(L)
            Hs.append(H)
            if t < len(self.downs):
                L = self.downs[t](H)
        return bicubic_up(y, self.scale) + self.tail(torch.cat(Hs, dim=1))
