"""Shared PyTorch helpers: FFT data step, image/tensor conversion, tiling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "to_tensor",
    "to_image",
    "psf2otf_t",
    "data_step_t",
    "upsample_zeros",
    "bicubic_up",
    "count_params",
]


def to_tensor(img: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """HWC float image -> 1xCxHxW tensor."""
    if img.ndim == 2:
        img = img[..., None]
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().unsqueeze(0).to(device)


def to_image(t: torch.Tensor) -> np.ndarray:
    a = t.detach().cpu().float().squeeze(0).numpy().transpose(1, 2, 0)
    return a[..., 0] if a.shape[2] == 1 else a


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def bicubic_up(y: torch.Tensor, scale: int) -> torch.Tensor:
    # align_corners=False matches the pixel-centre convention of cv2.resize
    return F.interpolate(y, scale_factor=scale, mode="bicubic", align_corners=False)


def upsample_zeros(y: torch.Tensor, scale: int) -> torch.Tensor:
    B, C, h, w = y.shape
    z = torch.zeros(B, C, h * scale, w * scale, dtype=y.dtype, device=y.device)
    z[..., ::scale, ::scale] = y
    return z


def psf2otf_t(kernel: torch.Tensor, shape: tuple[int, int], scale: int) -> torch.Tensor:
    """Batched OTF (B,1,H,W) for kernels (B,kh,kw); same convention as isr.fft.psf2otf."""
    B, kh, kw = kernel.shape
    H, W = shape
    o = (scale - 1) // 2
    h = torch.zeros(B, H, W, dtype=kernel.dtype, device=kernel.device)
    h[:, :kh, :kw] = kernel.flip(-1, -2)
    # flipped kernel tap j' = kh-1-j sits at index j'; we need it at (a - o - j) mod H
    # = j' - (kh-1-a) - o, so roll by -(kh-1-a) - o.
    ay, ax = (kh - 1) // 2, (kw - 1) // 2
    h = torch.roll(h, shifts=(-(kh - 1 - ay) - o, -(kw - 1 - ax) - o), dims=(-2, -1))
    return torch.fft.fft2(h).unsqueeze(1)


def _block_mean(a: torch.Tensor, s: int) -> torch.Tensor:
    B, C, H, W = a.shape
    return a.reshape(B, C, s, H // s, s, W // s).mean(dim=(2, 4))


class FFTContext:
    """FFT quantities that depend only on (y, kernel)."""

    def __init__(self, y: torch.Tensor, kernel: torch.Tensor, scale: int):
        self.s = scale
        H, W = y.shape[-2] * scale, y.shape[-1] * scale
        self.FB = psf2otf_t(kernel, (H, W), scale)
        self.FBC = torch.conj(self.FB)
        self.F2B = _block_mean(self.FB.abs() ** 2, scale)
        self.FBFy = self.FBC * torch.fft.fft2(upsample_zeros(y, scale))


def data_step_t(ctx: FFTContext, z: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """argmin_x ||y - A x||^2 + alpha ||x - z||^2 (alpha: (B,1,1,1) tensor)."""
    s = ctx.s
    FR = ctx.FBFy + torch.fft.fft2(alpha * z)
    FBR = _block_mean(ctx.FB * FR, s)
    invWBR = FBR / (ctx.F2B + alpha)
    FX = (FR - ctx.FBC * invWBR.repeat(1, 1, s, s)) / alpha
    return torch.real(torch.fft.ifft2(FX))
