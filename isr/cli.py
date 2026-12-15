"""Command-line interface.

Super-resolve a real low-resolution image::

    isr upscale photo.png -o photo_x4.png --method pnp_ffdnet

Simulate the degradation on an HR image, reconstruct, and report PSNR/SSIM::

    isr eval data/test/Set14/img_005.png --methods bicubic ibp tv dbpn_t4

List methods::

    isr list
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .degradation import Degradation, gaussian_kernel
from .io import imread, imwrite, modcrop
from .methods import METHODS, get_method, method_info
from .metrics import psnr, ssim


def _op(args, noise: float = 0.0) -> Degradation:
    k = None if args.blur is None else gaussian_kernel(args.scale, args.blur)
    return Degradation(scale=args.scale, kernel=k, noise_sigma=noise)


def cmd_list(_args):
    for m in METHODS:
        name, fam, it = method_info(m)
        print(f"{m:12s}  {name:36s} {fam:22s} {'iterative' if it else ''}")


def cmd_upscale(args):
    y = imread(args.input)
    op = _op(args, args.noise / 255)
    t = time.time()
    sr = get_method(args.method)(y, op)
    imwrite(args.output, sr)
    print(f"{args.method}: {y.shape[1]}x{y.shape[0]} -> {sr.shape[1]}x{sr.shape[0]} in {time.time() - t:.1f}s "
          f"-> {args.output}")


def cmd_eval(args):
    x = modcrop(imread(args.input), args.scale)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, -1)
    op = _op(args, args.noise / 255)
    y = (np.round(np.clip(op(x, 0), 0, 1) * 255) / 255).astype(np.float32)
    out = Path(args.out_dir) if args.out_dir else None
    if out:
        imwrite(out / "LR.png", y)
        imwrite(out / "HR.png", x)
    print(f"{'method':12s} {'PSNR':>7s} {'SSIM':>7s} {'time':>7s}")
    for m in args.methods:
        t = time.time()
        sr = get_method(m)(y, op)
        dt = time.time() - t
        print(f"{m:12s} {psnr(sr, x, args.scale):7.2f} {ssim(sr, x, args.scale):7.4f} {dt:6.1f}s")
        if out:
            imwrite(out / f"{m}.png", sr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="isr", description="Iterative super-resolution toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list available methods").set_defaults(fn=cmd_list)

    def common(p):
        p.add_argument("--scale", type=int, default=4)
        p.add_argument("--blur", type=float, default=None,
                       help="Gaussian blur sigma (HR px) of the degradation; default: bicubic kernel")
        p.add_argument("--noise", type=float, default=0.0, help="noise std on the 0-255 scale")

    p = sub.add_parser("upscale", help="super-resolve an LR image")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("-m", "--method", default="pnp_ffdnet", choices=list(METHODS))
    common(p)
    p.set_defaults(fn=cmd_upscale)

    p = sub.add_parser("eval", help="degrade an HR image, reconstruct and score it")
    p.add_argument("input")
    p.add_argument("--methods", nargs="+", default=["bicubic", "ibp", "pocs", "tv", "pnp_ffdnet"])
    p.add_argument("--out-dir", default=None, help="save LR/HR/SR images here")
    common(p)
    p.set_defaults(fn=cmd_eval)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
