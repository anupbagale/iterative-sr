"""Deep unfolding network for SR (a compact version of USRNet,
Zhang, Van Gool & Timofte, CVPR 2020).

The network *is* the HQS algorithm of :mod:`isr.classical.hqs`, unrolled for
``K`` iterations:

    x_k = argmin_x ||y - A x||^2 + alpha_k ||x - z_{k-1}||^2   # closed form (FFT)
    z_k = Prior(x_k, beta_k)                                   # small U-Net

and everything that a classical solver hand-tunes is learned end to end:

* the denoising prior (a tiny residual U-Net, shared across iterations);
* the per-iteration penalty ``alpha_k`` and prior strength ``beta_k``, predicted
  by a hyper-network from the noise level ``sigma`` and scale ``s``.

Because the blur kernel enters only through the analytic data step, a single
trained model handles any kernel and noise level given at test time
(non-blind SR), unlike feed-forward networks trained for one degradation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import FFTContext, data_step_t

__all__ = ["USRNet"]


class _ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(True), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class ResUNet(nn.Module):
    """Small residual U-Net denoiser taking an extra noise-level map."""

    def __init__(self, in_ch: int = 4, out_ch: int = 3, ch: tuple[int, ...] = (32, 64, 96), nb: int = 1):
        super().__init__()
        self.head = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(len(ch) - 1):
            self.downs.append(nn.Sequential(*[_ResBlock(ch[i]) for _ in range(nb)], nn.Conv2d(ch[i], ch[i + 1], 2, 2)))
        self.body = nn.Sequential(*[_ResBlock(ch[-1]) for _ in range(nb)])
        for i in reversed(range(len(ch) - 1)):
            self.ups.append(nn.Sequential(nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2), *[_ResBlock(ch[i]) for _ in range(nb)]))
        self.tail = nn.Conv2d(ch[0], out_ch, 3, padding=1)
        self.levels = len(ch) - 1

    def forward(self, x, noise_map):
        h, w = x.shape[-2:]
        m = 2**self.levels
        ph, pw = (-h) % m, (-w) % m
        inp = F.pad(torch.cat([x, noise_map], 1), (0, pw, 0, ph), mode="replicate")
        feats = [self.head(inp)]
        for d in self.downs:
            feats.append(d(feats[-1]))
        u = self.body(feats.pop())
        for up in self.ups:
            u = up(u) + feats.pop()
        return x + self.tail(u)[..., :h, :w]


class HyperNet(nn.Module):
    """(sigma, scale) -> per-iteration (alpha_k, beta_k), both positive."""

    def __init__(self, iters: int, hidden: int = 64):
        super().__init__()
        self.iters = iters
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(True),
            nn.Linear(hidden, hidden), nn.ReLU(True),
            nn.Linear(hidden, 2 * iters), nn.Softplus(),
        )

    def forward(self, sigma: torch.Tensor, scale: torch.Tensor):
        h = self.mlp(torch.stack([sigma * 255.0 / 25.0, scale / 4.0], dim=1)) + 1e-6
        return h[:, : self.iters], h[:, self.iters :]


class USRNet(nn.Module):
    def __init__(self, iters: int = 5, ch: tuple[int, ...] = (32, 64, 96), nb: int = 1):
        super().__init__()
        self.iters = iters
        self.prior = ResUNet(4, 3, ch, nb)
        self.hyper = HyperNet(iters)

    def forward(self, y: torch.Tensor, kernel: torch.Tensor, scale: int, sigma: torch.Tensor, return_all: bool = False):
        """
        y:      (B,3,h,w) LR image in [0, 1]
        kernel: (B,kh,kw) blur kernels (same convention as isr.degradation)
        sigma:  (B,) noise std in [0, 1]
        """
        B = y.shape[0]
        ctx = FFTContext(y, kernel, scale)
        # nearest-neighbour start, as in USRNet
        z = F.interpolate(y, scale_factor=scale, mode="nearest")
        s_t = torch.full((B,), float(scale), device=y.device)
        alphas, betas = self.hyper(sigma, s_t)
        outs = []
        for k in range(self.iters):
            a = alphas[:, k].view(B, 1, 1, 1)
            x = data_step_t(ctx, z, a)
            nmap = betas[:, k].view(B, 1, 1, 1).expand(B, 1, *x.shape[-2:])
            z = self.prior(x, nmap)
            outs.append(z)
        return outs if return_all else z
