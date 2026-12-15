"""Turn the raw CSV/JSON results into Markdown tables and figures.

    python scripts/make_report.py

Writes ``results/tables.md`` and ``assets/*.png``.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isr.methods import method_info  # noqa: E402

ASSETS = ROOT / "assets"
RES = ROOT / "results"
DATASETS = ["Set5", "Set14", "BSD100", "Urban100"]

# validated categorical palette (light mode), assigned in fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False, "text.color": TEXT,
})


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def params_of(method):
    ck = {"plain_cnn": "plain", "dbpn_t1": "dbpn1", "dbpn_t4": "dbpn4", "usrnet": "usrnet",
          "diffusion": "diffusion", "pnp_ffdnet": "ffdnet"}.get(method)
    if ck is None or not (ROOT / "checkpoints" / f"{ck}.pt").exists():
        return "-"
    import torch

    sd = torch.load(ROOT / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=False)["model"]
    n = sum(v.numel() for k, v in sd.items() if not k.endswith("ab"))
    return f"{n / 1e3:.0f}k"


def main_table(setting, title):
    p = RES / setting / "metrics.csv"
    if not p.exists():
        return "", {}
    rows = read_csv(p)
    agg = defaultdict(lambda: defaultdict(list))
    secs = defaultdict(list)
    for r in rows:
        agg[r["method"]][r["dataset"]].append((float(r["psnr"]), float(r["ssim"])))
        if r["dataset"] == "Set14":
            secs[r["method"]].append(float(r["seconds"]))
    order = [m for m in ["bicubic", "lanczos", "ibp", "ibp_adjoint", "pocs", "tv", "pnp_nlm", "pnp_ffdnet",
                         "plain_cnn", "dbpn_t1", "dbpn_t4", "usrnet", "diffusion"] if m in agg]
    ds = [d for d in DATASETS if any(d in agg[m] for m in order)]
    best = {d: max((np.mean([a for a, _ in agg[m][d]]) for m in order if agg[m][d]), default=0) for d in ds}
    full = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100}
    n_imgs = {d: max(len(agg[m][d]) for m in order) for d in ds}
    cols = [d if n_imgs[d] >= full.get(d, 0) else f"{d} (first {n_imgs[d]})" for d in ds]
    head = "| Method | Family | Params | " + " | ".join(cols) + " | s / img (Set14) |"
    sep = "|---|---|---:|" + "---:|" * len(ds) + "---:|"
    lines = [f"**{title}** - PSNR (dB) / SSIM on Y, {4}-pixel border shaved", "", head, sep]
    summary = {}
    for m in order:
        name, fam, _ = method_info(m)
        cells = []
        for d in ds:
            v = agg[m][d]
            if not v:
                cells.append("-")
                continue
            ps, ss = np.mean([a for a, _ in v]), np.mean([b for _, b in v])
            txt = f"{ps:.2f} / {ss:.4f}"
            cells.append(f"**{txt}**" if abs(ps - best[d]) < 5e-3 else txt)
            summary.setdefault(m, {})[d] = (ps, ss, len(v))
        t = f"{np.mean(secs[m]):.2f}" if secs[m] else "-"
        lines.append(f"| {name} | {fam} | {params_of(m)} | " + " | ".join(cells) + f" | {t} |")
        summary.setdefault(m, {})["sec"] = float(np.mean(secs[m])) if secs[m] else None
    lines += ["", "Images per set: " + ", ".join(f"{d} {n}" for d, n in n_imgs.items())]
    return "\n".join(lines), summary


def fig_convergence():
    p1, p2 = RES / "convergence/curves_clean.json", RES / "convergence/ibp_noise.json"
    if not p1.exists():
        return
    c = json.loads(p1.read_text())
    n = json.loads(p2.read_text()) if p2.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axes[0]
    labels = {"ibp": "IBP", "ibp_adjoint": "Landweber", "pocs": "POCS (sweeps)", "tv": "TV-HQS",
              "pnp_nlm": "PnP + NLM", "pnp_ffdnet": "PnP + FFDNet", "usrnet": "USRNet (stages)",
              "diffusion": "Diffusion (DDIM steps)"}
    for i, (k, lab) in enumerate(labels.items()):
        if k not in c:
            continue
        y = c[k]
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=SERIES[i], label=lab, marker="o" if len(y) <= 8 else None, ms=4)
    ax.set_xscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("PSNR (dB), Set5 + Set14")
    ax.set_title("Convergence, x4 bicubic (noise-free)", loc="left")
    lo = min(min(v) for v in c.values())
    ax.set_ylim(max(lo, min(c["ibp"]) - 1.5), None)
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16))

    ax = axes[1]
    for i, sn in enumerate([0, 2, 5, 10]):
        k = f"ibp_sigma{sn}"
        if k in n:
            ax.plot(np.arange(1, len(n[k]) + 1), n[k], color=SERIES[i], label=f"IBP, noise sigma={sn}/255")
            j = int(np.argmax(n[k]))
            ax.plot(j + 1, n[k][j], "o", color=SERIES[i], ms=5, mec="white", mew=1.5)
        k2 = f"pnp_ffdnet_sigma{sn}"
        if k2 in n:
            ax.axhline(n[k2][-1], color=SERIES[i], lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("PSNR (dB), Set5")
    ax.set_title("IBP under LR noise (dashed: PnP-FFDNet, final)", loc="left")
    ax.legend(ncol=2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.3, wspace=0.22)
    fig.savefig(ASSETS / "convergence.png")
    plt.close(fig)


def fig_multiframe():
    p = RES / "multiframe/metrics.csv"
    if not p.exists():
        return ""
    rows = read_csv(p)
    agg = defaultdict(list)
    reg = defaultdict(list)
    for r in rows:
        agg[(r["method"], r["shifts"], int(r["frames"]))].append(float(r["psnr"]))
        reg[int(r["frames"])].append(float(r["reg_err"]))
    frames = sorted({int(r["frames"]) for r in rows})
    series = [("mf_ibp", "true", "Multi-frame IBP, true shifts"), ("mf_ibp", "estimated", "Multi-frame IBP, estimated"),
              ("mf_btv", "estimated", "Multi-frame BTV (L1), estimated"),
              ("shift_and_add", "estimated", "Shift-and-add, estimated")]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, (m, s, lab) in enumerate(series):
        ax.plot(frames, [np.mean(agg[(m, s, f)]) for f in frames], color=SERIES[i], marker="o", ms=5, label=lab)
    for m, lab, ls in [("ibp_single", "single-frame IBP", "--"), ("bicubic", "bicubic", ":")]:
        v = np.mean(agg[(m, "-", 1)])
        ax.axhline(v, color=TEXT2, lw=1, ls=ls)
        ax.text(frames[-1], v + 0.08, lab, ha="right", va="bottom", color=TEXT2, fontsize=7.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(frames, [str(f) for f in frames])
    ax.set_xlabel("number of LR frames")
    ax.set_ylabel("PSNR (dB), Set5 + Set14")
    ax.set_title("Multi-frame SR, x4, Gaussian PSF", loc="left")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(ASSETS / "multiframe.png")
    plt.close(fig)

    head = "| Method | Shifts | " + " | ".join(f"N={f}" for f in frames) + " |"
    lines = ["**Multi-frame SR** - mean PSNR (dB) on Set5 + Set14, x4, Gaussian PSF sigma=1.2", "", head,
             "|---|---|" + "---:|" * len(frames)]
    for m, s, lab in [("bicubic", "-", "Bicubic (frame 0)"), ("ibp_single", "-", "IBP (frame 0)"),
                      ("shift_and_add", "true", "Shift-and-add"), ("shift_and_add", "estimated", "Shift-and-add"),
                      ("mf_ibp", "true", "Multi-frame IBP"), ("mf_ibp", "estimated", "Multi-frame IBP"),
                      ("mf_btv", "true", "Multi-frame BTV"), ("mf_btv", "estimated", "Multi-frame BTV")]:
        if s == "-":
            v = np.mean(agg[(m, s, 1)])
            cells = [f"{v:.2f}"] * len(frames)
        else:
            cells = [f"{np.mean(agg[(m, s, f)]):.2f}" for f in frames]
        lines.append(f"| {lab} | {s} | " + " | ".join(cells) + " |")
    lines.append("| *Registration error (HR px)* | estimated | " +
                 " | ".join(f"{np.mean(reg[f]):.3f}" if f > 1 else "-" for f in frames) + " |")
    return "\n".join(lines)


def fig_training():
    logs = {k: RES / "train_logs" / f"{k}.csv" for k in ["plain", "dbpn1", "dbpn4", "usrnet", "diffusion"]}
    labels = {"plain": "Plain CNN", "dbpn1": "DBPN, 1 stage", "dbpn4": "DBPN, 4 stages",
              "usrnet": "USRNet", "diffusion": "Residual diffusion"}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    any_ = False
    for i, (k, p) in enumerate(logs.items()):
        if not p.exists():
            continue
        r = read_csv(p)
        if not r:
            continue
        any_ = True
        ax.plot([int(a["iter"]) for a in r], [float(a["val_psnr"]) for a in r], color=SERIES[i], marker="o", ms=4,
                label=labels[k])
    if not any_:
        plt.close(fig)
        return
    ax.set_xlabel("training iteration")
    ax.set_ylabel("validation PSNR (dB)")
    ax.set_title("CPU training, x4 bicubic (10 held-out BSDS crops)", loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "training.png")
    plt.close(fig)


def fig_tradeoff(summary):
    pts = [(m, v["sec"], v["Set14"][0]) for m, v in summary.items() if v.get("sec") and "Set14" in v]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    short = {"ibp": "IBP", "ibp_adjoint": "Landweber", "pocs": "POCS", "tv": "TV-HQS", "pnp_nlm": "PnP + NLM",
             "pnp_ffdnet": "PnP + FFDNet", "usrnet": "USRNet", "diffusion": "Diffusion", "dbpn_t4": "DBPN-4",
             "dbpn_t1": "DBPN-1", "plain_cnn": "Plain CNN", "bicubic": "Bicubic", "lanczos": "Lanczos"}
    # (dx, dy, ha) label offsets in points, chosen so labels don't collide
    place = {"usrnet": (-6, 4, "right"), "tv": (6, -9, "left"), "ibp_adjoint": (-6, 4, "right"),
             "pocs": (6, -9, "left"), "diffusion": (-6, 4, "right")}
    for m, s, p in pts:
        it = method_info(m)[2]
        ax.plot(s, p, "o", ms=7, color=SERIES[0] if it else SERIES[1], mec="white", mew=1.5)
        dx, dy, ha = place.get(m, (6, 3, "left"))
        ax.annotate(short[m], (s, p), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=TEXT, ha=ha)
    ax.plot([], [], "o", color=SERIES[0], label="iterative")
    ax.plot([], [], "o", color=SERIES[1], label="single pass")
    ax.set_xscale("log")
    ax.set_xlabel("seconds per image on 1 CPU thread (Set14 mean, log scale)")
    ax.set_ylabel("PSNR (dB), Set14")
    ax.set_title("Quality vs. run time, x4 bicubic", loc="left")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(ASSETS / "tradeoff.png")
    plt.close(fig)


def main():
    ASSETS.mkdir(exist_ok=True)
    parts = []
    t1, s1 = main_table("bicubic", "Table 1. x4 SR, bicubic degradation, noise-free (8-bit LR)")
    t2, _ = main_table("gauss_noise", "Table 2. x4 SR, Gaussian blur sigma=1.6 + noise sigma=5/255")
    for t in (t1, t2, fig_multiframe()):
        if t:
            parts.append(t)
    fig_convergence()
    fig_training()
    fig_tradeoff(s1)
    (RES / "tables.md").write_text("\n\n".join(parts) + "\n")
    (RES / "summary.json").write_text(json.dumps(s1, indent=1))
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
