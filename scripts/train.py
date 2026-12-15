"""Train any of the learned models.

    python scripts/train.py --model dbpn4                    # CPU-sized preset
    python scripts/train.py --model dbpn4 --profile gpu      # paper-sized run on a GPU
    python scripts/train.py --model usrnet --iters 20000 --device cuda

Presets live in ``PRESETS`` below. ``cpu`` presets are what produced the
checkpoints and numbers in this repository (one CPU thread each,
about 10-40 min per model); ``gpu`` presets are larger models trained for longer.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isr.deep import build_model, count_params, super_resolve  # noqa: E402
from isr.deep.data import ImageBank, split_train_val  # noqa: E402
from isr.degradation import Degradation  # noqa: E402
from isr.io import imread, modcrop  # noqa: E402
from isr.metrics import psnr  # noqa: E402

# name -> (kind, model kwargs, training kwargs) for each profile
PRESETS = {
    "cpu": {
        "ffdnet": ("ffdnet", dict(channels=48, layers=8), dict(task="denoise", iters=8000, batch=16, patch=64, lr=1e-3)),
        "plain": ("plain", dict(scale=4, channels=48, blocks=10), dict(task="bicubic", iters=3000, batch=16, patch=64, lr=5e-4)),
        "dbpn1": ("dbpn", dict(scale=4, channels=24, feat=48, stages=1), dict(task="bicubic", iters=3000, batch=16, patch=64, lr=5e-4)),
        "dbpn4": ("dbpn", dict(scale=4, channels=24, feat=48, stages=4), dict(task="bicubic", iters=3000, batch=16, patch=64, lr=5e-4)),
        "usrnet": ("usrnet", dict(iters=4, ch=(24, 48, 72), nb=1), dict(task="random", iters=3000, batch=8, patch=64, lr=5e-4)),
        "diffusion": ("diffusion", dict(scale=4, ch=(24, 48, 96)), dict(task="diffusion", iters=5000, batch=12, patch=64, lr=5e-4)),
    },
    "gpu": {
        "ffdnet": ("ffdnet", dict(channels=96, layers=12), dict(task="denoise", iters=100000, batch=64, patch=96, lr=1e-3)),
        "plain": ("plain", dict(scale=4, channels=64, blocks=16), dict(task="bicubic", iters=100000, batch=16, patch=128, lr=2e-4)),
        "dbpn1": ("dbpn", dict(scale=4, channels=64, feat=128, stages=1), dict(task="bicubic", iters=100000, batch=16, patch=128, lr=2e-4)),
        "dbpn4": ("dbpn", dict(scale=4, channels=64, feat=128, stages=4), dict(task="bicubic", iters=100000, batch=16, patch=128, lr=2e-4)),
        "usrnet": ("usrnet", dict(iters=8, ch=(64, 128, 256), nb=2), dict(task="random", iters=100000, batch=16, patch=96, lr=1e-4)),
        "diffusion": ("diffusion", dict(scale=4, ch=(64, 128, 256)), dict(task="diffusion", iters=200000, batch=32, patch=128, lr=1e-4)),
    },
}


def load_val(files, n_crop=128, scale=4):
    """Centre crops of held-out training images, degraded with the bicubic model."""
    op = Degradation(scale=scale)
    out = []
    for f in files:
        x = modcrop(imread(f), scale)
        h, w = x.shape[:2]
        i, j = (h - n_crop) // 2, (w - n_crop) // 2
        x = x[i : i + n_crop, j : j + n_crop]
        y = (np.round(np.clip(op.A(x), 0, 1) * 255) / 255).astype(np.float32)
        out.append((x, y))
    return out


def validate(model, kind, task, val, device):
    model.eval()
    if task == "denoise":
        rng = np.random.default_rng(0)
        ps = []
        for x, _ in val:
            n = (x + rng.normal(0, 25 / 255, x.shape)).astype(np.float32)
            t = torch.from_numpy(n.transpose(2, 0, 1))[None].to(device)
            with torch.no_grad():
                d = model(t, torch.tensor([25 / 255], device=device))[0].cpu().numpy().transpose(1, 2, 0)
            ps.append(psnr(d, x, 0, y_only=False))
    else:
        steps = 10
        ps = [psnr(super_resolve(model, kind, y, 4, steps=steps), x, 4) for x, y in val]
    model.train()
    return float(np.mean(ps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(PRESETS["cpu"]))
    ap.add_argument("--profile", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--iters", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--train-dir", default=str(ROOT / "data/train/BSDS200"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints"))
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from the saved checkpoint (weights only)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    kind, model_kw, tr = PRESETS[args.profile][args.model]
    tr = dict(tr)
    for k in ("iters", "batch", "lr"):
        if getattr(args, k) is not None:
            tr[k] = getattr(args, k)

    train_files, val_files = split_train_val(args.train_dir)
    bank = ImageBank(train_files, scale=4, seed=args.seed)
    val = load_val(val_files)
    dev = torch.device(args.device)
    model = build_model(kind, **model_kw).to(dev)
    start = 1
    ck_path = Path(args.out) / f"{args.model}.pt"
    if args.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        start = ck["config"]["iters_done"] + 1
        print(f"resuming from iteration {start - 1}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    lr_at = lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * i / tr["iters"]))  # warm-up + cosine
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_at(i + start - 1))
    print(f"{args.model}: {kind} {model_kw}  params={count_params(model):,}  {tr}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "results" / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(log_dir / f"{args.model}.csv", "a" if start > 1 else "w", newline="")
    log = csv.writer(log_f)
    if start == 1:
        log.writerow(["iter", "loss", "val_psnr", "seconds"])

    prev = 0.0
    if start > 1:
        rows = list(csv.reader(open(log_dir / f"{args.model}.csv")))
        prev = float(rows[-1][3]) if len(rows) > 1 else 0.0
    t0 = time.time() - prev
    run_loss = 0.0
    for it in range(start, tr["iters"] + 1):
        task = tr["task"]
        if task == "denoise":
            clean, noisy, sigma = bank.noise_batch(tr["batch"], tr["patch"])
            loss = F.mse_loss(model(noisy.to(dev), sigma.to(dev)), clean.to(dev))
        elif task == "bicubic":
            hr, lr = bank.bicubic_batch(tr["batch"], tr["patch"])
            loss = F.l1_loss(model(lr.to(dev)), hr.to(dev))
        elif task == "random":
            hr, lr, k, s = bank.random_degradation_batch(tr["batch"], tr["patch"])
            loss = F.l1_loss(model(lr.to(dev), k.to(dev), 4, s.to(dev)), hr.to(dev))
        elif task == "diffusion":
            hr, lr = bank.bicubic_batch(tr["batch"], tr["patch"])
            loss = model.loss(hr.to(dev), lr.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()

        if it % args.val_every == 0 or it == tr["iters"]:
            vp = validate(model, kind, task, val, dev)
            el = time.time() - t0
            avg = run_loss / args.val_every
            run_loss = 0.0
            log.writerow([it, f"{avg:.5f}", f"{vp:.3f}", f"{el:.0f}"])
            log_f.flush()
            print(f"[{args.model}] it {it}/{tr['iters']} loss {avg:.4f} val {vp:.2f} dB  {el/60:.1f} min", flush=True)
            torch.save(
                {"model": model.state_dict(), "config": {"name": args.model, "kind": kind, "model_kw": model_kw,
                                                          "train": tr, "profile": args.profile, "iters_done": it}},
                out_dir / f"{args.model}.pt",
            )
    log_f.close()


if __name__ == "__main__":
    main()
