"""Visual comparison figures for the README (assets/*.png).

    python scripts/make_figures.py

Needs the trained checkpoints. Runs every method on a few test images,
crops a detailed region, and lays the crops out with their PSNR.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isr.classical import ibp  # noqa: E402
from isr.deep import load_checkpoint  # noqa: E402
from isr.deep.common import to_image, to_tensor  # noqa: E402
from isr.degradation import Degradation, gaussian_kernel  # noqa: E402
from isr.io import imread, modcrop  # noqa: E402
from isr.methods import get_method, method_info  # noqa: E402
from isr.metrics import psnr  # noqa: E402

ASSETS = ROOT / "assets"
TEXT2 = "#666666"


def load(ds, name, op, seed=0):
    x = modcrop(imread(ROOT / "data/test" / ds / f"{name}.png"), 4)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, -1)
    y = np.round(np.clip(op(x, seed), 0, 1) * 255) / 255
    return x, y.astype(np.float32)


def best_crop(x, size):
    """Window with the most mid-frequency detail (where methods differ most)."""
    g = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    # detail at a scale the LR image still carries (skip fully aliased textures)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    e = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    e = cv2.boxFilter(e, -1, (size, size), normalize=True)
    h, w = g.shape
    m = size // 2 + 8
    sub = e[m:h - m, m:w - m]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    return i + m - size // 2, j + m - size // 2


def grid(rows, methods, path, size=96, title=None):
    n = len(methods) + 2
    fig, axes = plt.subplots(len(rows), n, figsize=(1.55 * n, 1.7 * len(rows) + (0.35 if title else 0)))
    axes = np.atleast_2d(axes)
    for r, (label, x, y, outs, crop) in enumerate(rows):
        i, j = crop
        s = 4
        lr_crop = y[i // s:(i + size) // s, j // s:(j + size) // s]
        panels = [("LR (nearest)", cv2.resize(lr_crop, (size, size), interpolation=cv2.INTER_NEAREST), None)]
        panels += [(method_info(m)[0], outs[m], psnr(outs[m], x, 4)) for m in methods]
        panels += [("Ground truth", x, None)]
        for c, (name, img, p) in enumerate(panels):
            ax = axes[r, c]
            im = img if name.startswith("LR") else img[i:i + size, j:j + size]
            ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(name.replace(" (", "\n("), fontsize=7)
            if p is not None:  # overlay: fixed-aspect image axes leave no room for x-labels
                ax.text(0.03, 0.04, f"{p:.2f} dB", transform=ax.transAxes, fontsize=6.5, color="white",
                        bbox=dict(facecolor="black", alpha=0.6, linewidth=0, pad=1.5))
            if c == 0:
                ax.set_ylabel(label, fontsize=7, color=TEXT2)
    if title:
        fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.3, rect=(0, 0, 1, 0.93 if title else 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_bicubic():
    op = Degradation(4)
    methods = ["bicubic", "ibp", "tv", "pnp_ffdnet", "dbpn_t4", "usrnet", "diffusion"]
    rows = []
    for ds, name in [("Urban100", "img_004"), ("Set14", "img_014"), ("BSD100", "img_085")]:
        x, y = load(ds, name, op, seed=1)
        outs = {m: get_method(m)(y, op) for m in methods}
        rows.append((f"{ds}/{name}", x, y, outs, best_crop(x, 96)))
        print(ds, name, {m: round(psnr(o, x, 4), 2) for m, o in outs.items()}, flush=True)
    grid(rows, methods, ASSETS / "visual_bicubic.png",
         title="x4, bicubic degradation (PSNR of the full image)")


def fig_noise():
    op = Degradation(4, gaussian_kernel(4, 1.6), noise_sigma=5 / 255)
    methods = ["bicubic", "ibp", "tv", "pnp_ffdnet", "dbpn_t4", "usrnet"]
    rows = []
    for ds, name in [("Set14", "img_008"), ("Urban100", "img_062")]:
        x, y = load(ds, name, op, seed=2)
        outs = {m: get_method(m)(y, op) for m in methods}
        rows.append((f"{ds}/{name}", x, y, outs, best_crop(x, 96)))
        print(ds, name, {m: round(psnr(o, x, 4), 2) for m, o in outs.items()}, flush=True)
    grid(rows, methods, ASSETS / "visual_noise.png",
         title="x4, Gaussian blur sigma=1.6 + noise sigma=5/255 (DBPN was trained on bicubic only)")


def fig_iterations():
    """What the estimate looks like as iterations progress."""
    op = Degradation(4)
    x, y = load("Set5", "img_003", op, seed=1)
    i, j = best_crop(x, 96)
    snaps = {}
    keep = {0, 2, 9, 29}
    ibp(y, op, 30, 1.5, callback=lambda it, e: snaps.__setitem__(it, e.copy()) if it in keep else None)
    model, _ = load_checkpoint(ROOT / "checkpoints/diffusion.pt")
    g = torch.Generator().manual_seed(0)
    _, traj = model.sample(to_tensor(y), steps=20, generator=g, return_traj=True)
    rows = [("IBP", [(f"iter {k + 1}", snaps[k]) for k in sorted(keep)]),
            ("Diffusion\n(x0 estimate)", [(f"step {k}", to_image(traj[k - 1])) for k in (1, 5, 10, 20)])]
    fig, axes = plt.subplots(2, 5, figsize=(8, 4.0))
    for r, (lab, items) in enumerate(rows):
        for c, (name, img) in enumerate(items):
            ax = axes[r, c]
            ax.imshow(np.clip(img[i:i + 96, j:j + 96], 0, 1), interpolation="nearest")
            ax.set_title(name, fontsize=7)
            ax.set_xlabel(f"{psnr(img, x, 4):.2f} dB", fontsize=7, color=TEXT2)
        axes[r, 0].set_ylabel(lab, fontsize=8, color=TEXT2)
        ax = axes[r, 4]
        ax.imshow(x[i:i + 96, j:j + 96], interpolation="nearest")
        ax.set_title("Ground truth", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(pad=0.3, h_pad=1.2)
    fig.savefig(ASSETS / "iterations.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    ASSETS.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["bicubic", "noise", "iterations"]
    if "bicubic" in which:
        fig_bicubic()
    if "noise" in which:
        fig_noise()
    if "iterations" in which:
        fig_iterations()
