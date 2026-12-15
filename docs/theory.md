# Theory notes

This document derives every method in the repository from one observation
model. Notation: `x` is the HR image (N pixels), `y` the LR image (N/s²
pixels), `s` the scale factor.

## 1. Observation model

$$
y = D_s\,(k \ast x) + n = A x + n, \qquad n \sim \mathcal{N}(0, \sigma_n^2 I)
$$

* `k` - blur kernel (the camera PSF, or the anti-aliasing filter of `imresize`)
* `D_s` - keep one pixel out of every `s × s` block
* `A = D_s K` - the linear forward operator; `Aᵀ = Kᵀ U_s` where `U_s` inserts zeros

`A` has far fewer rows than columns (N/s² equations, N unknowns), so infinitely
many HR images explain the same LR image. Every method below is a way of
picking one, and the methods differ in *how much prior knowledge* they
inject.

**Sampling convention.** LR pixel `i` is centred on HR coordinate
`s·i + (s−1)/2` (pixel-centre alignment, as in `cv2.resize` and MATLAB
`imresize`). With an even scale the centre falls between HR pixels, so the
kernels for even scales have an even number of taps. Getting this wrong
shifts the reconstruction by up to 1.5 px at ×4 and costs ~1–2 dB, which is a
common bug in SR code; `tests/test_operators.py` checks it.

## 2. Iterative Back-Projection (Irani & Peleg, 1991)

$$
x^{t+1} = x^{t} + \lambda\, P\big(y - A x^{t}\big)
$$

Simulate the LR image of the current guess, compare it with the real one, and
push the error back onto the HR grid with a back-projection operator `P`.

* `P = bicubic upsampling` (the original paper): fast, but not a gradient, so
  convergence is not guaranteed in general (it is in practice for these kernels).
* `P = Aᵀ` turns IBP into **Landweber iteration**, i.e. gradient descent on
  `½‖y − Ax‖²`. It converges for `0 < λ < 2/‖A‖²`; `ibp(..., backproject="adjoint")`
  normalises by `‖A‖²` (estimated by power iteration), so `step ∈ (0, 2)`.

Starting from the bicubic image, Landweber converges to the solution of
`Ax = y` that is closest to that start. There is **no prior**, so with noisy
LR images the iterates first improve and then start fitting the noise
("semi-convergence"). The iteration count acts as the regulariser; see the
right panel of `assets/convergence.png`.

## 3. Projection Onto Convex Sets (POCS)

Each LR pixel defines a slab `Cᵢ = {x : |aᵢᵀx − yᵢ| ≤ δ}`, a convex set (`aᵢ` is
row `i` of `A`). The amplitude constraint `{0 ≤ x ≤ 1}` is convex too.
Alternating projections onto convex sets converge to a point of their
intersection. The projection onto one slab is

$$
x \leftarrow x + \frac{\operatorname{shrink}_\delta(y_i - a_i^\top x)}{\|a_i\|^2}\, a_i,
\qquad \operatorname{shrink}_\delta(r)=\operatorname{sign}(r)\max(|r|-\delta,0).
$$

**Vectorised but exact.** Two pixels whose footprints `aᵢ`, `aⱼ` do not
overlap can be projected simultaneously without changing the result. With a
`K`-tap kernel, pixels whose indices agree modulo `P = ⌈K/s⌉` never overlap, so
one sweep becomes `P²` exact block projections (16 for ×4 bicubic). The
dead-zone `δ` lets POCS stop fitting once the residual is within the noise.

## 4. MAP estimation and half-quadratic splitting

Adding a prior `Φ` gives the MAP problem

$$
\hat{x} = \arg\min_x \frac{1}{2\sigma_n^2}\|y - Ax\|^2 + \lambda\, \Phi(x).
$$

HQS introduces `z ≈ x` and alternates two easy sub-problems:

$$
\begin{aligned}
x_k &= \arg\min_x \|y - Ax\|^2 + \alpha_k \|x - z_{k-1}\|^2 && \text{(data step)}\\
z_k &= \arg\min_z \tfrac{1}{2\sigma_k^2}\|z - x_k\|^2 + \Phi(z) = \mathrm{Denoise}(x_k, \sigma_k) && \text{(prior step)}
\end{aligned}
$$

with `α_k = λσ_n²/σ_k²`. The prior step is exactly a Gaussian denoising
problem at noise level `σ_k`. Over the iterations `σ_k` decays geometrically
from 49/255 down to about the noise level (the DPIR schedule): early
iterations lean on the prior, late ones on the data.

### The data step has a closed form

Under circular boundary conditions, `K` is diagonalised by the FFT, and
`D_sᵀD_s` becomes an average over `s × s` blocks of the spectrum. This gives
the analytic solution of Zhao et al. (TIP 2016):

$$
x = \frac{1}{\alpha}\Big(r - \bar F_B \odot \big[\,(F_B r)_{\Downarrow s} \oslash \big((|F_B|^2)_{\Downarrow s}+\alpha\big)\big]_{\Uparrow s}\Big),
\quad r = \bar F_B\, \mathcal{F}(U_s y) + \alpha\, \mathcal{F}(z)
$$

where `⇓s` averages the `s × s` grid of distinct frequency blocks. It is
implemented once in NumPy (`isr/fft.py`) and once in PyTorch
(`isr/deep/common.py`), and the two are tested against each other and against
the normal equations. Real images are not periodic, so the LR image is
reflect-padded by 8 pixels before solving and the padding is cropped after.

### Choices of prior

| Prior step | Method | File |
|---|---|---|
| TV proximal operator (Chambolle 2004) | TV-regularised SR | `classical/hqs.py::tv_sr` |
| Non-local means | Plug-and-Play | `pnp_sr(..., "nlm")` |
| BM3D (optional) | Plug-and-Play | `pnp_sr(..., "bm3d")` |
| FFDNet-style CNN trained on Gaussian denoising | Plug-and-Play (DPIR-like) | `pnp_sr(..., "ffdnet")` |

Plug-and-play is the key idea: the solver never needs `Φ` explicitly, only a
denoiser, so any denoiser becomes an image prior. The CNN denoiser is trained
for *denoising only*. It never sees a super-resolution example, yet plugged into
HQS it handles any kernel, scale and noise level.

## 5. Multi-frame SR

With `M` frames `y_m = A W_m x + n_m` (`W_m` a sub-pixel translation), the
system is no longer under-determined once `M ≥ s²` frames with diverse shifts are
available: the frames sample the HR grid at different phases.

* **Registration** - phase correlation gives a coarse shift; ECC
  (enhanced correlation coefficient) refines it to a few hundredths of an HR pixel
  (0.03–0.06 px mean error in `results/multiframe`).
* **Shift-and-add** - place every LR sample at its HR position, then fill gaps by
  normalised convolution. Fast, but the result is still blurred by `k`.
* **Multi-frame IBP** - `x ← x + λ/M Σ_m W_mᵀ P(y_m − A W_m x)`.
* **Robust BTV** (Farsiu et al., 2004) - L1 data term (robust to registration
  outliers) plus bilateral total variation,
  `Σ_m ‖y_m − A W_m x‖₁ + λ Σ_{l,m} α^{|l|+|m|} ‖x − S_x^l S_y^m x‖₁`,
  minimised by sub-gradient descent with a diminishing step.

## 6. Learned iterative methods

### DBPN: back-projection as layers

An up-projection unit computes `H₀ = up(L)`, `e = down(H₀) − L`,
`H = H₀ + up(e)`. That is one IBP step in feature space, where `up`/`down` are
learned (de)convolutions instead of fixed resampling. Stacking `T` up/down
units unrolls `T` back-projection iterations. The ablation `dbpn_t1` vs
`dbpn_t4` isolates the effect of this feedback.

### USRNet: unfolded HQS

The network *is* Section 4 unrolled for `K` iterations: the closed-form FFT
data step stays analytic (so the kernel and noise level are inputs), the
prior step is a small residual U-Net, and a hyper-network maps `(σ_n, s)` to
the per-iteration `(α_k, β_k)`. Trained end-to-end on random Gaussian kernels
and noise levels, one model covers every degradation in that family. A
feed-forward network trained on bicubic data cannot do that (Table 2).

### Residual diffusion: iterative refinement from noise

A conditional DDPM generates the residual `r = x − bicubic(y)` from noise,
conditioned on `bicubic(y)`. The U-Net predicts `v = √ᾱ ε − √(1−ᾱ) r₀`
(v-parameterisation) and sampling uses DDIM with 20 steps. Each step is a
refinement of the estimate. Unlike all methods above, the result is a *sample*
from the posterior rather than its mean or mode, so it trades PSNR
(which rewards the blurry posterior mean) for sharper texture.

## References

1. M. Irani, S. Peleg. *Improving resolution by image registration.* CVGIP 1991.
2. H. Stark, P. Oskoui. *High-resolution image recovery from image-plane arrays using convex projections.* JOSA A 1989.
3. A. Patti, M. Sezan, A. Tekalp. *Superresolution video reconstruction with arbitrary sampling lattices and nonzero aperture time.* IEEE TIP 1997.
4. A. Chambolle. *An algorithm for total variation minimization and applications.* JMIV 2004.
5. S. Farsiu, M. Robinson, M. Elad, P. Milanfar. *Fast and robust multiframe super resolution.* IEEE TIP 2004.
6. G. Evangelidis, E. Psarakis. *Parametric image alignment using enhanced correlation coefficient maximization.* IEEE TPAMI 2008.
7. S. Venkatakrishnan, C. Bouman, B. Wohlberg. *Plug-and-play priors for model based reconstruction.* GlobalSIP 2013.
8. N. Zhao, Q. Wei, A. Basarab, et al. *Fast single image super-resolution using a new analytical solution for ℓ2–ℓ2 problems.* IEEE TIP 2016.
9. K. Zhang, W. Zuo, L. Zhang. *FFDNet: toward a fast and flexible solution for CNN-based image denoising.* IEEE TIP 2018.
10. M. Haris, G. Shakhnarovich, N. Ukita. *Deep back-projection networks for super-resolution.* CVPR 2018.
11. K. Zhang, L. Van Gool, R. Timofte. *Deep unfolding network for image super-resolution.* CVPR 2020.
12. K. Zhang, Y. Li, W. Zuo, et al. *Plug-and-play image restoration with deep denoiser prior (DPIR).* IEEE TPAMI 2021.
13. C. Saharia, J. Ho, W. Chan, et al. *Image super-resolution via iterative refinement (SR3).* IEEE TPAMI 2022.
14. J. Song, C. Meng, S. Ermon. *Denoising diffusion implicit models.* ICLR 2021.
15. T. Salimans, J. Ho. *Progressive distillation for fast sampling of diffusion models* (v-parameterisation). ICLR 2022.
16. J.-B. Huang, A. Singh, N. Ahuja. *Single image super-resolution from transformed self-exemplars.* CVPR 2015 (Urban100; source of the test images).
