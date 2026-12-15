"""Grid-search the hyper-parameters of the classical/PnP solvers.

Tuning uses 10 *held-out training images* (never the test sets) under two
degradations:

* ``clean`` - x4 bicubic kernel, 8-bit LR, no extra noise (the standard benchmark)
* ``noisy`` - x4 Gaussian blur (sigma=1.6) + Gaussian noise (sigma=5/255)

Per-iteration PSNR is recorded with a callback, so the best iteration count
comes for free. Results go to ``results/tuning.json``; the chosen values are
copied into ``TUNED`` in ``isr/methods.py``.

    python scripts/tune_classical.py                 # all methods
    python scripts/tune_classical.py --methods tv ibp
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isr.classical import ibp, pnp_sr, pocs, tv_sr  # noqa: E402
from isr.deep.data import split_train_val  # noqa: E402
from isr.degradation import Degradation, gaussian_kernel  # noqa: E402
from isr.io import imread, modcrop  # noqa: E402
from isr.metrics import psnr  # noqa: E402

SETTINGS = {
    "clean": dict(kernel=None, noise=0.0),
    "noisy": dict(kernel=("gaussian", 1.6), noise=5 / 255),
}


def make_op(setting: str, scale: int = 4) -> Degradation:
    cfg = SETTINGS[setting]
    k = None if cfg["kernel"] is None else gaussian_kernel(scale, cfg["kernel"][1])
    return Degradation(scale=scale, kernel=k, noise_sigma=cfg["noise"])


def load_pairs(op: Degradation, crop: int = 240, seed: int = 0):
    _, val = split_train_val(ROOT / "data/train/BSDS200")
    pairs = []
    for i, f in enumerate(val):
        x = modcrop(imread(f), op.scale)
        h, w = x.shape[:2]
        x = x[(h - crop) // 2 : (h + crop) // 2, (w - crop) // 2 : (w + crop) // 2]
        y = np.round(np.clip(op(x, seed + i), 0, 1) * 255) / 255
        pairs.append((x, y.astype(np.float32)))
    return pairs


def curve(fn, pairs, scale, n_iter):
    """Mean PSNR after each iteration (shape (n_iter,))."""
    acc = np.zeros(n_iter)
    for x, y in pairs:
        trace = []
        fn(y, lambda it, est: trace.append(psnr(est, x, scale)))
        acc += np.array(trace[:n_iter])
    return acc / len(pairs)


def tune(method: str, setting: str, pairs, op) -> dict:
    s = op.scale
    sn = op.noise_sigma
    best = {"psnr": -1}

    def consider(params, c, final_only=False):
        # HQS schedules depend on the total iteration count, so for them only
        # the final iterate is meaningful.
        it = len(c) - 1 if final_only else int(np.argmax(c))
        if c[it] > best["psnr"]:
            best.clear()
            best.update(params, iters=it + 1, psnr=float(c[it]))

    if method in ("ibp", "ibp_adjoint"):
        bp = "bicubic" if method == "ibp" else "adjoint"
        n = 100 if method == "ibp" else 200
        for step in ([0.25, 0.5, 1.0, 1.5, 2.0] if bp == "bicubic" else [0.5, 1.0, 1.5, 1.9]):
            consider({"step": step}, curve(lambda y, cb: ibp(y, op, n, step, bp, callback=cb), pairs, s, n))
    elif method == "pocs":
        deltas = [0.0, 0.5 / 255, 1 / 255, 2 / 255] if sn == 0 else [sn, 2 * sn, 3 * sn, 4 * sn]
        for d in deltas:
            consider({"delta": d}, curve(lambda y, cb: pocs(y, op, 20, d, callback=cb), pairs, s, 20))
    elif method == "tv":
        for w, lam in itertools.product([0.05, 0.1, 0.2, 0.4, 0.6, 1.0], [0.03, 0.1, 0.23, 0.5]):
            consider({"weight_scale": w, "lam": lam},
                     curve(lambda y, cb: tv_sr(y, op, 24, weight_scale=w, lam=lam, callback=cb), pairs, s, 24), True)
    elif method == "pnp_nlm":
        for h, lam in itertools.product([0.3, 0.45, 0.6, 0.8, 1.0], [0.03, 0.1, 0.23]):
            consider({"h_scale": h, "lam": lam},
                     curve(lambda y, cb: pnp_sr(y, op, "nlm", 24, denoiser_kw={"h_scale": h}, lam=lam, callback=cb),
                           pairs, s, 24), True)
    elif method == "pnp_ffdnet":
        from isr.deep.ffdnet import load_ffdnet_denoiser

        den = load_ffdnet_denoiser(ROOT / "checkpoints/ffdnet.pt")
        for lam in [0.03, 0.1, 0.23, 0.5, 1.0, 2.0]:
            consider({"lam": lam}, curve(lambda y, cb: pnp_sr(y, op, den, 24, lam=lam, callback=cb), pairs, s, 24), True)
    else:
        raise ValueError(method)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["ibp", "ibp_adjoint", "pocs", "tv", "pnp_nlm", "pnp_ffdnet"])
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--out", default=str(ROOT / "results/tuning.json"))
    args = ap.parse_args()

    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    for setting in args.settings:
        op = make_op(setting)
        pairs = load_pairs(op)
        for m in args.methods:
            t = time.time()
            best = tune(m, setting, pairs, op)
            res.setdefault(m, {})[setting] = best
            print(f"{m:12s} {setting:6s} -> {best}  ({time.time() - t:.0f}s)", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
