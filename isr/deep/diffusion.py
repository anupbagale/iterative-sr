"""Residual diffusion model for SR (in the spirit of SR3, Saharia et al. 2021,
and later residual formulations such as ResShift).

Instead of generating the whole HR image, the model generates the
*residual* ``r = x - bicubic(y)`` conditioned on ``bicubic(y)``. The residual
holds only high-frequency detail, which makes the model far cheaper to
train; that is what makes CPU training feasible here.

Sampling is iterative refinement: starting from pure noise, a U-Net
denoises step by step (DDIM, Song et al. 2021) towards a plausible
residual. Diffusion SR therefore trades a little PSNR for sharper,
more natural-looking texture, and different seeds give different
plausible outputs.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import bicubic_up

__all__ = ["TimeUNet", "ResidualDiffusionSR"]


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class _TBlock(nn.Module):
    """Residual block with FiLM-style time conditioning."""

    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, 2 * cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(temb)[..., None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class TimeUNet(nn.Module):
    def __init__(self, in_ch: int = 6, out_ch: int = 3, ch: tuple[int, ...] = (32, 64, 128), tdim: int = 128):
        super().__init__()
        self.tdim = tdim
        self.temb = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.head = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        self.enc = nn.ModuleList()
        self.pool = nn.ModuleList()
        for i in range(len(ch)):
            cin = ch[i - 1] if i else ch[0]
            self.enc.append(_TBlock(cin, ch[i], tdim))
            if i < len(ch) - 1:
                self.pool.append(nn.Conv2d(ch[i], ch[i], 3, stride=2, padding=1))
        self.mid = _TBlock(ch[-1], ch[-1], tdim)
        self.dec = nn.ModuleList()
        self.upc = nn.ModuleList()
        for i in reversed(range(len(ch) - 1)):
            self.upc.append(nn.Conv2d(ch[i + 1], ch[i], 3, padding=1))
            self.dec.append(_TBlock(2 * ch[i], ch[i], tdim))
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], out_ch, 3, padding=1))
        self.levels = len(ch) - 1

    def forward(self, x, t):
        h0, w0 = x.shape[-2:]
        m = 2**self.levels
        x = F.pad(x, (0, (-w0) % m, 0, (-h0) % m), mode="replicate")
        temb = self.temb(timestep_embedding(t, self.tdim))
        h = self.head(x)
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h, temb)
            if i < self.levels:
                skips.append(h)
                h = self.pool[i](h)
        h = self.mid(h, temb)
        for upc, blk in zip(self.upc, self.dec):
            h = upc(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = blk(torch.cat([h, skips.pop()], 1), temb)
        return self.out(h)[..., :h0, :w0]


def cosine_alphas_cumprod(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, T, T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class ResidualDiffusionSR(nn.Module):
    def __init__(self, scale: int = 4, T: int = 1000, res_scale: float = 0.2, ch: tuple[int, ...] = (32, 64, 128)):
        super().__init__()
        self.scale = scale
        self.T = T
        self.res_scale = res_scale  # residual / res_scale has roughly unit range
        self.net = TimeUNet(6, 3, ch)
        self.register_buffer("ab", cosine_alphas_cumprod(T))

    def _cond(self, y):
        up = bicubic_up(y, self.scale)
        return up, up * 2 - 1

    def loss(self, x_hr: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """v-prediction objective (Salimans & Ho, 2022)."""
        up, c = self._cond(y)
        r0 = (x_hr - up) / self.res_scale
        B = x_hr.shape[0]
        t = torch.randint(0, self.T, (B,), device=x_hr.device)
        ab = self.ab[t].view(B, 1, 1, 1)
        eps = torch.randn_like(r0)
        rt = ab.sqrt() * r0 + (1 - ab).sqrt() * eps
        v = ab.sqrt() * eps - (1 - ab).sqrt() * r0
        return F.mse_loss(self.net(torch.cat([rt, c], 1), t), v)

    @torch.no_grad()
    def sample(self, y: torch.Tensor, steps: int = 20, eta: float = 0.0, generator: torch.Generator | None = None,
               return_traj: bool = False):
        """DDIM sampling. Returns the HR estimate (and optionally intermediates)."""
        up, c = self._cond(y)
        B = y.shape[0]
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        r = torch.randn(up.shape, generator=generator, device=up.device)
        traj = []
        for i, t in enumerate(ts):
            ab = self.ab[t]
            tt = torch.full((B,), t, device=up.device, dtype=torch.long)
            v = self.net(torch.cat([r, c], 1), tt)
            r0 = ab.sqrt() * r - (1 - ab).sqrt() * v
            eps = (1 - ab).sqrt() * r + ab.sqrt() * v
            if return_traj:
                traj.append((up + r0 * self.res_scale).clamp(0, 1))
            if i == len(ts) - 1:
                r = r0
                break
            ab_next = self.ab[ts[i + 1]]
            sig = eta * ((1 - ab_next) / (1 - ab) * (1 - ab / ab_next)).sqrt()
            noise = torch.randn(r.shape, generator=generator, device=r.device) if eta > 0 else 0.0
            r = ab_next.sqrt() * r0 + (1 - ab_next - sig**2).clamp(min=0).sqrt() * eps + sig * noise
        out = (up + r * self.res_scale).clamp(0, 1)
        return (out, traj) if return_traj else out
