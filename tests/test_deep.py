import numpy as np
import pytest

torch = pytest.importorskip("torch")

from isr.deep import build_model, super_resolve  # noqa: E402
from isr.deep.common import FFTContext, data_step_t, psf2otf_t  # noqa: E402
from isr.deep.data import pad_kernel  # noqa: E402
from isr.degradation import bicubic_kernel, gaussian_kernel  # noqa: E402
from isr.fft import DataStepFFT, psf2otf  # noqa: E402


@pytest.mark.parametrize("k", [gaussian_kernel(4, 1.3, 24), pad_kernel(bicubic_kernel(4), 24)])
def test_torch_fft_matches_numpy(k):
    assert np.allclose(psf2otf(k, (64, 64), 4), psf2otf_t(torch.from_numpy(k)[None].double(), (64, 64), 4)[0, 0])
    rng = np.random.default_rng(0)
    y, z = rng.random((16, 16, 3)), rng.random((64, 64, 3))
    xn = DataStepFFT(y, k, 4)(z, 0.03)
    ctx = FFTContext(torch.from_numpy(y.transpose(2, 0, 1))[None].float(), torch.from_numpy(k)[None].float(), 4)
    xt = data_step_t(ctx, torch.from_numpy(z.transpose(2, 0, 1))[None].float(), torch.tensor(0.03).view(1, 1, 1, 1))
    assert np.abs(xn - xt[0].numpy().transpose(1, 2, 0)).max() < 1e-4


@pytest.mark.parametrize(
    "kind,kw",
    [
        ("plain", dict(scale=4, channels=8, blocks=2)),
        ("dbpn", dict(scale=4, channels=8, feat=8, stages=2)),
        ("usrnet", dict(iters=2, ch=(8, 16, 16))),
        ("diffusion", dict(scale=4, ch=(8, 16, 16))),
    ],
)
def test_models_output_shape(kind, kw):
    torch.manual_seed(0)
    model = build_model(kind, **kw).eval()
    y = np.random.default_rng(0).random((13, 17, 3)).astype(np.float32)  # odd sizes on purpose
    out = super_resolve(model, kind, y, 4, steps=2)
    assert out.shape == (52, 68, 3)
    assert np.isfinite(out).all()


def test_ffdnet_shape():
    net = build_model("ffdnet", channels=8, layers=3)
    x = torch.rand(2, 3, 15, 20)
    assert net(x, torch.tensor([0.1, 0.2])).shape == x.shape
