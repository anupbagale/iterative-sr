import numpy as np
import pytest
from skimage import data as skdata

from isr.classical import bicubic, ibp, pnp_sr, pocs, tv_sr
from isr.classical.multiframe import estimate_shifts, multiframe_ibp, simulate_burst
from isr.degradation import Degradation, gaussian_kernel
from isr.io import modcrop
from isr.metrics import psnr


@pytest.fixture(scope="module")
def case():
    x = skdata.astronaut()[100:292, 150:342].astype(np.float32) / 255  # 192x192 RGB
    op = Degradation(scale=4)
    y = np.round(op(x) * 255) / 255
    return x, y.astype(np.float32), op


def test_ibp_beats_bicubic_and_reduces_residual(case):
    x, y, op = case
    base = psnr(bicubic(y, 4), x, 4)
    res = []
    sr = ibp(y, op, iters=20, callback=lambda it, e: res.append(np.abs(y - op.A(e)).mean()))
    assert psnr(sr, x, 4) > base + 0.3
    assert res[-1] < res[0]


def test_landweber_converges(case):
    x, y, op = case
    sr = ibp(y, op, iters=60, backproject="adjoint")
    assert psnr(sr, x, 4) > psnr(bicubic(y, 4), x, 4)


def test_pocs_reaches_data_consistency(case):
    x, y, op = case
    sr = pocs(y, op, iters=8, delta=0.5 / 255)
    # most LR pixels satisfy |a_i x - y_i| <= delta (+ small tolerance from clipping/borders)
    frac = np.mean(np.abs(op.A(sr) - y)[8:-8, 8:-8] <= 2 / 255)
    assert frac > 0.95
    assert psnr(sr, x, 4) > psnr(bicubic(y, 4), x, 4)


@pytest.mark.parametrize("solver", ["tv", "nlm"])
def test_hqs_solvers(case, solver):
    x, y, op = case
    sr = tv_sr(y, op, iters=12) if solver == "tv" else pnp_sr(y, op, "nlm", iters=12)
    assert sr.shape == x.shape
    assert psnr(sr, x, 4) > psnr(bicubic(y, 4), x, 4) + 0.3


def test_registration_and_multiframe():
    x = modcrop(skdata.astronaut()[100:292, 150:342].astype(np.float32) / 255, 4)
    op = Degradation(4, gaussian_kernel(4, 1.2))
    frames, true = simulate_burst(x, op, 6, rng=3)
    est = estimate_shifts(frames, 4)
    assert np.abs(est - true).max() < 0.25  # HR pixels
    single = psnr(ibp(frames[0], op, 20), x, 4)
    multi = psnr(multiframe_ibp(frames, est, op, 20), x, 4)
    assert multi > single + 0.5
