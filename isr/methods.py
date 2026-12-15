"""One registry of every SR method, with a common call signature.

    from isr.methods import get_method
    sr = get_method("pnp_ffdnet")(y, op)          # y: LR image, op: Degradation

Each method receives the LR image and the :class:`~isr.degradation.Degradation`
that produced it. Model-based methods use the kernel and noise level from
``op``; feed-forward networks ignore it (they assume the degradation they
were trained on).

Default hyper-parameters were tuned on 10 held-out BSDS training images
(``scripts/tune_classical.py``), never on the test sets.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from .classical import bicubic, ibp, lanczos, pnp_sr, pocs, tv_sr
from .degradation import Degradation

__all__ = ["METHODS", "get_method", "CHECKPOINTS", "method_info"]

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"

Method = Callable[[np.ndarray, Degradation], np.ndarray]


def _noisy(op: Degradation) -> bool:
    return op.noise_sigma > 1.0 / 255


# --- tuned hyper-parameters (see scripts/tune_classical.py) ----------------
TUNED = {
    "ibp": {"clean": dict(iters=28, step=2.0), "noisy": dict(iters=9, step=0.25)},
    "ibp_adjoint": {"clean": dict(iters=200, step=1.9), "noisy": dict(iters=2, step=1.9)},
    "pocs": {"clean": dict(iters=20, delta=0.0), "noisy": dict(iters=20, delta=5 / 255)},
    "tv": {"clean": dict(weight_scale=0.2, lam=0.23), "noisy": dict(weight_scale=0.4, lam=0.1)},
    "pnp_nlm": {"clean": dict(h_scale=0.45, lam=0.1), "noisy": dict(h_scale=0.8, lam=0.03)},
    "pnp_ffdnet": {"clean": dict(lam=0.23), "noisy": dict(lam=0.23)},
}


def _p(name: str, op: Degradation) -> dict:
    return dict(TUNED[name]["noisy" if _noisy(op) else "clean"])


def _bicubic(y, op):
    return bicubic(y, op.scale)


def _lanczos(y, op):
    return lanczos(y, op.scale)


def _ibp(y, op):
    return ibp(y, op, backproject="bicubic", **_p("ibp", op))


def _ibp_adj(y, op):
    return ibp(y, op, backproject="adjoint", **_p("ibp_adjoint", op))


def _pocs(y, op):
    p = _p("pocs", op)
    if _noisy(op):
        p["delta"] = op.noise_sigma  # tuned optimum was delta = sigma_n
    return pocs(y, op, **p)


def _tv(y, op):
    return tv_sr(y, op, **_p("tv", op))


def _pnp_nlm(y, op):
    p = _p("pnp_nlm", op)
    return pnp_sr(y, op, "nlm", denoiser_kw={"h_scale": p.pop("h_scale")}, **p)


@lru_cache(maxsize=None)
def _ffdnet():
    from .deep.ffdnet import load_ffdnet_denoiser

    return load_ffdnet_denoiser(CHECKPOINTS / "ffdnet.pt")


def _pnp_ffdnet(y, op):
    return pnp_sr(y, op, _ffdnet(), **_p("pnp_ffdnet", op))


@lru_cache(maxsize=None)
def _net(name: str):
    from .deep import load_checkpoint

    return load_checkpoint(CHECKPOINTS / f"{name}.pt")


def _deep(name: str) -> Method:
    def run(y, op, steps: int = 20, seed: int = 0):
        from .deep import super_resolve

        model, cfg = _net(name)
        return super_resolve(model, cfg["kind"], y, op.scale, kernel=op.kernel,
                             noise_sigma=op.noise_sigma, steps=steps, seed=seed)

    return run


METHODS: dict[str, Method] = {
    "bicubic": _bicubic,
    "lanczos": _lanczos,
    "ibp": _ibp,
    "ibp_adjoint": _ibp_adj,
    "pocs": _pocs,
    "tv": _tv,
    "pnp_nlm": _pnp_nlm,
    "pnp_ffdnet": _pnp_ffdnet,
    "plain_cnn": _deep("plain"),
    "dbpn_t1": _deep("dbpn1"),
    "dbpn_t4": _deep("dbpn4"),
    "usrnet": _deep("usrnet"),
    "diffusion": _deep("diffusion"),
}

# display name, family, iterative?
_INFO = {
    "bicubic": ("Bicubic", "interpolation", False),
    "lanczos": ("Lanczos-4", "interpolation", False),
    "ibp": ("IBP (Irani-Peleg)", "classical iterative", True),
    "ibp_adjoint": ("IBP-adjoint (Landweber)", "classical iterative", True),
    "pocs": ("POCS", "classical iterative", True),
    "tv": ("TV-MAP (HQS)", "classical iterative", True),
    "pnp_nlm": ("PnP-HQS + NLM", "plug-and-play", True),
    "pnp_ffdnet": ("PnP-HQS + FFDNet", "plug-and-play", True),
    "plain_cnn": ("Plain CNN", "deep feed-forward", False),
    "dbpn_t1": ("DBPN, 1 stage", "deep back-projection", False),
    "dbpn_t4": ("DBPN, 4 stages", "deep back-projection", True),
    "usrnet": ("USRNet (unfolded HQS)", "deep unfolding", True),
    "diffusion": ("Residual diffusion (20 DDIM steps)", "diffusion", True),
}


def method_info(name: str) -> tuple[str, str, bool]:
    return _INFO[name]


def get_method(name: str) -> Method:
    try:
        return METHODS[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; choose from {sorted(METHODS)}") from None
