"""Multi-frame SR experiment: PSNR as a function of the number of frames.

For every image in Set5 and Set14 a burst of N LR frames with random
sub-pixel shifts is simulated (x4, Gaussian PSF sigma=1.2, 8-bit). We compare

* single-frame baselines on frame 0 (bicubic, IBP),
* shift-and-add,
* multi-frame IBP and robust multi-frame BTV,

with *true* shifts (an upper bound) and with *estimated* shifts
(phase correlation + ECC), and record registration error.

    python scripts/exp_multiframe.py --frames 1 2 4 8 16
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isr.classical import bicubic, ibp  # noqa: E402
from isr.classical.multiframe import (  # noqa: E402
    estimate_shifts,
    multiframe_btv,
    multiframe_ibp,
    shift_and_add,
    simulate_burst,
)
from isr.degradation import Degradation, gaussian_kernel  # noqa: E402
from isr.io import imread, list_images, modcrop  # noqa: E402
from isr.metrics import psnr, ssim  # noqa: E402


def _work(job):
    path, ds, n, idx = job
    op = Degradation(4, gaussian_kernel(4, 1.2))
    x = modcrop(imread(path), 4)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, -1)
    frames, true = simulate_burst(x, op, n, rng=idx * 100 + n)
    est = estimate_shifts(frames, 4)
    reg_err = float(np.abs(est - true)[1:].mean()) if n > 1 else 0.0
    rows = []

    def add(method, shifts_kind, sr, dt):
        rows.append(dict(dataset=ds, image=Path(path).stem, frames=n, method=method, shifts=shifts_kind,
                         psnr=f"{psnr(sr, x, 4):.4f}", ssim=f"{ssim(sr, x, 4):.5f}",
                         reg_err=f"{reg_err:.4f}", seconds=f"{dt:.2f}"))

    def timed(method, kind, fn):
        t = time.time()
        sr = fn()
        add(method, kind, sr, time.time() - t)

    timed("bicubic", "-", lambda: bicubic(frames[0], 4))
    timed("ibp_single", "-", lambda: ibp(frames[0], op, 30))
    for kind, sh in (("true", true), ("estimated", est)):
        timed("shift_and_add", kind, lambda: shift_and_add(frames, sh, op))
        timed("mf_ibp", kind, lambda: multiframe_ibp(frames, sh, op, 30))
        timed("mf_btv", kind, lambda: multiframe_btv(frames, sh, op, 50))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--datasets", nargs="*", default=["Set5", "Set14"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    jobs = [(str(p), ds, n, i) for ds in args.datasets for i, p in enumerate(list_images(ROOT / "data/test" / ds))
            for n in args.frames]
    out = ROOT / "results" / "multiframe"
    out.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "image", "frames", "method", "shifts", "psnr", "ssim", "reg_err", "seconds"]
    with open(out / "metrics.csv", "w", newline="") as f, get_context("spawn").Pool(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, rows in enumerate(pool.imap_unordered(_work, jobs), 1):
            w.writerows(rows)
            f.flush()
            print(f"[{i}/{len(jobs)}] {rows[0]['image']} N={rows[0]['frames']}", flush=True)


if __name__ == "__main__":
    main()
