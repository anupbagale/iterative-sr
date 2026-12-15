"""Benchmark SR methods on the standard test sets.

    python scripts/benchmark.py --setting bicubic                       # main table
    python scripts/benchmark.py --datasets Urban100                     # all 100 Urban100 images
    python scripts/benchmark.py --setting gauss_noise --datasets Set5 Set14
    python scripts/benchmark.py --methods ibp tv --datasets Set5 --workers 2

Results are appended to ``results/<setting>/metrics.csv`` (one row per image
and method), so an interrupted run resumes where it stopped. ``--save``
writes the SR images to ``results/<setting>/images/`` for figures.

Settings
--------
* ``bicubic``     - x4, anti-aliased bicubic kernel, 8-bit LR (standard SR benchmark)
* ``gauss_noise`` - x4, Gaussian blur sigma=1.6, noise sigma=5/255, 8-bit LR
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isr.degradation import Degradation, gaussian_kernel  # noqa: E402
from isr.io import imread, imwrite, list_images, modcrop  # noqa: E402
from isr.metrics import psnr, ssim  # noqa: E402

SETTINGS = {
    "bicubic": dict(kernel=None, noise=0.0),
    "gauss_noise": dict(kernel=1.6, noise=5 / 255),
}
ALL_METHODS = ["bicubic", "lanczos", "ibp", "ibp_adjoint", "pocs", "tv", "pnp_nlm", "pnp_ffdnet",
               "plain_cnn", "dbpn_t1", "dbpn_t4", "usrnet", "diffusion"]
FIELDS = ["dataset", "image", "method", "psnr", "ssim", "lpips", "seconds", "h", "w"]


def make_op(setting: str, scale: int = 4) -> Degradation:
    cfg = SETTINGS[setting]
    k = None if cfg["kernel"] is None else gaussian_kernel(scale, cfg["kernel"])
    return Degradation(scale=scale, kernel=k, noise_sigma=cfg["noise"])


def load_case(path: Path, op: Degradation, seed: int):
    x = modcrop(imread(path), op.scale)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, -1)
    y = np.round(np.clip(op(x, seed), 0, 1) * 255) / 255
    return x, y.astype(np.float32)


def _work(job):
    setting, dataset, path, idx, methods, save, use_lpips = job
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from isr.methods import get_method

    op = make_op(setting)
    x, y = load_case(Path(path), op, seed=1000 + idx)
    rows = []
    for m in methods:
        t = time.time()
        sr = get_method(m)(y, op)
        dt = time.time() - t
        row = dict(dataset=dataset, image=Path(path).stem, method=m,
                   psnr=f"{psnr(sr, x, op.scale):.4f}", ssim=f"{ssim(sr, x, op.scale):.5f}",
                   lpips="", seconds=f"{dt:.3f}", h=x.shape[0], w=x.shape[1])
        if use_lpips:
            from isr.metrics import lpips

            row["lpips"] = f"{lpips(sr, x, op.scale):.4f}"
        rows.append(row)
        if save:
            imwrite(ROOT / "results" / setting / "images" / dataset / m / f"{Path(path).stem}.png", sr)
    if save:
        imwrite(ROOT / "results" / setting / "images" / dataset / "HR" / f"{Path(path).stem}.png", x)
        imwrite(ROOT / "results" / setting / "images" / dataset / "LR" / f"{Path(path).stem}.png", y)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", default="bicubic", choices=list(SETTINGS))
    ap.add_argument("--datasets", nargs="*", default=["Set5", "Set14", "BSD100", "Urban100:20"],
                    help="dataset names; NAME:N keeps the first N images")
    ap.add_argument("--methods", nargs="*", default=ALL_METHODS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--save", action="store_true", help="save SR images")
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs `pip install lpips`)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per dataset")
    args = ap.parse_args()

    out_dir = ROOT / "results" / args.setting
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "metrics.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            done = {(r["dataset"], r["image"], r["method"]) for r in csv.DictReader(f)}

    jobs = []
    for spec in args.datasets:
        ds, _, n = spec.partition(":")  # "Urban100:20" -> first 20 images
        files = list_images(ROOT / "data" / "test" / ds)
        if n:
            files = files[: int(n)]
        elif args.limit:
            files = files[: args.limit]
        for idx, p in enumerate(files):
            todo = [m for m in args.methods if (ds, p.stem, m) not in done]
            if todo:
                jobs.append((args.setting, ds, str(p), idx, todo, args.save, args.lpips))
    print(f"{len(jobs)} images to process with {args.workers} workers", flush=True)

    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        t0 = time.time()
        with get_context("spawn").Pool(args.workers) as pool:
            for i, rows in enumerate(pool.imap_unordered(_work, jobs), 1):
                w.writerows(rows)
                f.flush()
                r = rows[0]
                print(f"[{i}/{len(jobs)}] {r['dataset']}/{r['image']}  {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
