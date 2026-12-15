import numpy as np
import pytest

from isr.degradation import Degradation, bicubic_kernel, gaussian_kernel
from isr.fft import DataStepFFT, circular_A, psf2otf

SCALES = [2, 3, 4]


def _kernels(s):
    return [bicubic_kernel(s), gaussian_kernel(s, 1.2)]


@pytest.mark.parametrize("s", SCALES)
def test_adjoint_is_exact_with_zero_border(s):
    rng = np.random.default_rng(0)
    for k in _kernels(s):
        op = Degradation(scale=s, kernel=k, border="zero")
        x = rng.standard_normal((16 * s, 12 * s)).astype(np.float32)
        y = rng.standard_normal((16, 12)).astype(np.float32)
        lhs = np.vdot(op.A(x), y)
        rhs = np.vdot(x, op.AT(y, x.shape))
        assert lhs == pytest.approx(rhs, rel=1e-4)


@pytest.mark.parametrize("s", SCALES)
def test_kernels_are_normalised_and_constant_preserving(s):
    for k in _kernels(s):
        assert k.sum() == pytest.approx(1.0, abs=1e-6)
        op = Degradation(scale=s, kernel=k)
        y = op.A(np.full((8 * s, 8 * s), 0.3, np.float32))
        assert np.allclose(y, 0.3, atol=1e-5)


@pytest.mark.parametrize("s", SCALES)
def test_fft_operator_matches_spatial_operator(s):
    """Circular FFT model and spatial model agree away from borders."""
    rng = np.random.default_rng(1)
    for k in _kernels(s):
        x = rng.random((20 * s, 20 * s)).astype(np.float32)
        y_sp = Degradation(scale=s, kernel=k).A(x)
        y_ff = circular_A(x, k, s)
        m = k.shape[0] // s + 1
        assert np.allclose(y_sp[m:-m, m:-m], y_ff[m:-m, m:-m], atol=1e-5)


@pytest.mark.parametrize("s", SCALES)
def test_fft_data_step_solves_normal_equations(s):
    rng = np.random.default_rng(2)
    k = gaussian_kernel(s, 1.0)
    H = 16 * s
    y = rng.random((16, 16))
    z = rng.random((H, H))
    alpha = 0.05
    x = DataStepFFT(y, k, s)(z, alpha).astype(np.float64)

    otf = psf2otf(k, (H, H), s)

    def A(v):
        return np.real(np.fft.ifft2(otf * np.fft.fft2(v)))[::s, ::s]

    def AT(r):
        u = np.zeros((H, H))
        u[::s, ::s] = r
        return np.real(np.fft.ifft2(np.conj(otf) * np.fft.fft2(u)))

    grad = AT(A(x) - y) + alpha * (x - z)
    assert np.abs(grad).max() < 1e-4


def test_power_iteration_norm():
    op = Degradation(scale=4)
    lam = op.norm_sq()
    # A^T A for a normalised kernel and s x s decimation has norm of order 1/s^2
    assert 0.5 / 16 < lam < 3 / 16
