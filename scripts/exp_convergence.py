"""PSNR vs. iteration for every iterative method.

1. ``curves_clean.json`` - x4 bicubic, Set5 + Set14: IBP, Landweber, POCS,
   TV, PnP (NLM / FFDNet), USRNet stage outputs, diffusion DDIM steps.
2. ``ibp_noise.json`` - IBP on Set5 with increasing LR noise: shows the
   "semi-convergence" of unregularised back-projection (PSNR peaks, then
   drops as the noise gets fitted), and how regularised PnP behaves.

    python scripts/exp_convergence.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isr.classical import ibp, pnp_sr, pocs, tv_sr  # noqa: E402
from isr.deep import load_checkpoint  # noqa: E402
from isr.deep.common import to_image, to_tensor  # noqa: E402
from isr.deep.data import pad_kernel  # noqa: E402
from isr.degradation import Degradation, bicubic_kernel  # noqa: E402
from isr.fft import crop_hr, pad_lr  # noqa: E402
from isr.io import imread, list_images, modcrop  # noqa: E402
from isr.methods import TUNED, _ffdnet  # noqa: E402
from isr.metrics import psnr  # noqa: E402

OUT = ROOT / "results" / "convergence"


def cases(op, datasets, seed0=1000):
    out = []
    for ds in datasets:
        for i, p in enumerate(list_images(ROOT / "data/test" / ds)):
            x = modcrop(imread(p), 4)
            if x.ndim == 2:
                x = np.repeat(x[..., None], 3, -1)
            y = np.round(np.clip(op(x, seed0 + i), 0, 1) * 255) / 255
            out.append((x, y.astype(np.float32)))
    return out


def mean_curve(run, pairs):
    curves = []
    for x, y in pairs:
        tr = []
        run(y, lambda it, est: tr.append(psnr(est, x, 4)))
        curves.append(tr)
    n = min(map(len, curves))
    return np.mean([c[:n] for c in curves], 0).tolist()


def usrnet_curve(pairs):
    model, _ = load_checkpoint(ROOT / "checkpoints/usrnet.pt")
    k = torch.from_numpy(pad_kernel(bicubic_kernel(4), 24))[None].float()
    curves = []
    with torch.no_grad():
        for x, y in pairs:
            outs = model(to_tensor(pad_lr(y, 8)), k, 4, torch.tensor([0.5 / 255]), return_all=True)
            curves.append([psnr(np.clip(crop_hr(to_image(o), 8, 4), 0, 1), x, 4) for o in outs])
    return np.mean(curves, 0).tolist()


def diffusion_curve(pairs, steps=20):
    model, _ = load_checkpoint(ROOT / "checkpoints/diffusion.pt")
    curves = []
    for x, y in pairs:
        g = torch.Generator().manual_seed(0)
        _, traj = model.sample(to_tensor(y), steps=steps, generator=g, return_traj=True)
        curves.append([psnr(to_image(t), x, 4) for t in traj])
    return np.mean(curves, 0).tolist()


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    op = Degradation(4)
    pairs = cases(op, ["Set5", "Set14"])
    T = TUNED
    res = {}
    res["ibp"] = mean_curve(lambda y, cb: ibp(y, op, 100, T["ibp"]["clean"]["step"], callback=cb), pairs)
    res["ibp_adjoint"] = mean_curve(
        lambda y, cb: ibp(y, op, 200, T["ibp_adjoint"]["clean"]["step"], "adjoint", callback=cb), pairs)
    res["pocs"] = mean_curve(lambda y, cb: pocs(y, op, 20, T["pocs"]["clean"]["delta"], callback=cb), pairs)
    tvp = T["tv"]["clean"]
    res["tv"] = mean_curve(lambda y, cb: tv_sr(y, op, weight_scale=tvp["weight_scale"], lam=tvp["lam"], callback=cb),
                           pairs)
    nl = T["pnp_nlm"]["clean"]
    res["pnp_nlm"] = mean_curve(
        lambda y, cb: pnp_sr(y, op, "nlm", denoiser_kw={"h_scale": nl["h_scale"]}, lam=nl["lam"], callback=cb), pairs)
    res["pnp_ffdnet"] = mean_curve(
        lambda y, cb: pnp_sr(y, op, _ffdnet(), lam=T["pnp_ffdnet"]["clean"]["lam"], callback=cb), pairs)
    res["usrnet"] = usrnet_curve(pairs)
    res["diffusion"] = diffusion_curve(pairs)
    (OUT / "curves_clean.json").write_text(json.dumps(res, indent=1))
    print({k: (round(v[-1], 2), int(np.argmax(v)) + 1, round(max(v), 2)) for k, v in res.items()})

    # IBP semi-convergence under noise
    noise = {}
    for sn in [0, 2, 5, 10]:
        opn = Degradation(4, noise_sigma=sn / 255)
        pn = cases(opn, ["Set5"])
        noise[f"ibp_sigma{sn}"] = mean_curve(lambda y, cb: ibp(y, opn, 100, 1.0, callback=cb), pn)
        noise[f"pnp_ffdnet_sigma{sn}"] = mean_curve(
            lambda y, cb: pnp_sr(y, opn, _ffdnet(), lam=T["pnp_ffdnet"]["clean"]["lam"], callback=cb), pn)
    (OUT / "ibp_noise.json").write_text(json.dumps(noise, indent=1))
    print({k: (round(v[-1], 2), int(np.argmax(v)) + 1, round(max(v), 2)) for k, v in noise.items()})


if __name__ == "__main__":
    main()
