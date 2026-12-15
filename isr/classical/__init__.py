"""Classical (non-learned) super-resolution methods."""
from .hqs import hqs_sr, pnp_sr, tv_sr
from .ibp import ibp
from .interp import bicubic, bilinear, lanczos, nearest, upscale
from .pocs import pocs

__all__ = ["bicubic", "bilinear", "lanczos", "nearest", "upscale", "ibp", "pocs", "hqs_sr", "pnp_sr", "tv_sr"]
