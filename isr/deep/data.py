"""On-the-fly training batches: random HR crops, degraded with the same
operator used for evaluation (:mod:`isr.degradation`)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..degradation import Degradation, bicubic_kernel, gaussian_kernel
from ..fft import circular_A
from ..io import list_images

__all__ = ["ImageBank", "pad_kernel", "split_train_val"]


def split_train_val(folder: str | Path, n_val: int = 10) -> tuple[list[Path], list[Path]]:
    """Deterministic split: the last ``n_val`` images are held out for validation/tuning."""
    files = list_images(folder)
    return files[:-n_val], files[-n_val:]


def pad_kernel(k: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad a kernel symmetrically to ``size`` taps (keeps its centre)."""
    p = (size - k.shape[0]) // 2
    if p < 0 or (size - k.shape[0]) % 2:
        raise ValueError("cannot pad kernel to that size")
    return np.pad(k, p)


class ImageBank:
    """Holds training images in memory (uint8) and samples batches."""

    def __init__(self, files: list[Path], scale: int = 4, seed: int = 0):
        self.imgs = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]
        self.scale = scale
        self.rng = np.random.default_rng(seed)
        self.bic_op = Degradation(scale=scale)

    def _crop(self, patch: int) -> np.ndarray:
        img = self.imgs[self.rng.integers(len(self.imgs))]
        h, w = img.shape[:2]
        i, j = self.rng.integers(0, h - patch + 1), self.rng.integers(0, w - patch + 1)
        x = img[i : i + patch, j : j + patch].astype(np.float32) / 255.0
        if self.rng.random() < 0.5:
            x = x[:, ::-1]
        x = np.rot90(x, self.rng.integers(4))
        return np.ascontiguousarray(x)

    @staticmethod
    def _t(a: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack(a).transpose(0, 3, 1, 2).copy()).float()

    def bicubic_batch(self, batch: int, patch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """HR crops and their bicubic-degraded, 8-bit quantised LR versions."""
        hr, lr = [], []
        for _ in range(batch):
            x = self._crop(patch)
            y = np.round(np.clip(self.bic_op.A(x), 0, 1) * 255) / 255
            hr.append(x)
            lr.append(y.astype(np.float32))
        return self._t(hr), self._t(lr)

    def random_degradation_batch(
        self, batch: int, patch: int, ksize: int = 24, sigma_range=(0.6, 2.6), max_noise: float = 15 / 255,
        p_bicubic: float = 0.25,
    ):
        """Random kernel + noise per sample (for the unfolded network).

        LR images are generated with *circular* convolution so they match
        the FFT data step exactly; at test time images are reflect-padded.
        """
        s = self.scale
        hr, lr, ks, sig = [], [], [], []
        for _ in range(batch):
            x = self._crop(patch)
            if self.rng.random() < p_bicubic:
                k = bicubic_kernel(s)
            else:
                k = gaussian_kernel(s, self.rng.uniform(*sigma_range), size=ksize)
            k = pad_kernel(k, ksize)
            n = self.rng.uniform(0, max_noise) if self.rng.random() > 0.2 else 0.0
            y = circular_A(x, k, s) + self.rng.normal(0, n, (patch // s, patch // s, 3)).astype(np.float32)
            y = np.round(np.clip(y, 0, 1) * 255) / 255
            hr.append(x)
            lr.append(y.astype(np.float32))
            ks.append(k)
            sig.append(max(n, 0.5 / 255))
        return self._t(hr), self._t(lr), torch.from_numpy(np.stack(ks)).float(), torch.tensor(sig).float()

    def noise_batch(self, batch: int, patch: int, max_sigma: float = 55 / 255):
        clean = self._t([self._crop(patch) for _ in range(batch)])
        # half the batch at low noise: plug-and-play spends most iterations there
        hi = self.rng.uniform(0, max_sigma, batch)
        lo = self.rng.uniform(0, 15 / 255, batch)
        sigma = torch.from_numpy(np.where(self.rng.random(batch) < 0.5, lo, hi)).float()
        noisy = clean + torch.randn_like(clean) * sigma.view(-1, 1, 1, 1)
        return clean, noisy, sigma
