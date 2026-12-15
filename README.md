# Iterative Super-Resolution Reconstruction

**From Irani–Peleg back-projection (1991) to diffusion models: 13 iterative and
non-iterative super-resolution methods, implemented from scratch on one shared
image-formation model and benchmarked under identical conditions.**

[![tests](https://github.com/YOUR_USERNAME/iterative-sr/actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

![Visual comparison at x4](assets/visual_bicubic.png)

<sub>x4 bicubic degradation. Crops chosen automatically as the most detailed 96x96 window; numbers are PSNR of the whole image.</sub>

Super-resolution (SR) recovers a high-resolution (HR) image `x` from a
low-resolution (LR) observation `y = D_s(k * x) + n`. The problem is
ill-posed: many HR images map to the same LR image. *Iterative* methods solve
it by repeatedly simulating the LR image of the current estimate, comparing
it with the observation, and correcting the estimate. This repository follows
that idea through four generations:

| Generation | Methods implemented | What is "iterated" |
|---|---|---|
| Classical reconstruction | IBP, Landweber, POCS, TV-MAP, multi-frame IBP / BTV | a hand-designed update rule |
| Plug-and-play | HQS + NLM / BM3D / CNN denoiser | a solver whose prior is any denoiser |
| Deep unfolding | DBPN (learned back-projection), USRNet (unrolled HQS) | a fixed number of *learned* iterations |
| Generative | Residual diffusion (DDIM sampling) | denoising steps from pure noise |

Everything is built on a single, tested degradation operator, so the methods
are directly comparable. See **[docs/theory.md](docs/theory.md)** for the math behind each one.

---

## Highlights

* **One forward model, tested.** `A = D_s K` with an exact adjoint, pixel-centre sampling that matches `imresize`, and a closed-form FFT solver whose NumPy and PyTorch versions agree to 1e-6. 26 unit tests cover it.
* **The prior matters more than the solver.** IBP, Landweber and POCS all minimise data error only. They land within 0.03 dB of each other (Set5: 29.36-29.39 dB). Adding a TV or NLM prior inside HQS adds another +0.7 to +0.9 dB.
* **Learned feedback helps.** At the same training budget, DBPN with 4 back-projection stages beats its 1-stage ablation by +0.36 to +0.83 dB on every test set. It also beats a plain feed-forward CNN by 0.08 to 0.24 dB, though DBPN-4 has twice as many parameters.
* **Unfolding generalises.** One USRNet model, given the kernel and noise level at test time, is the best method on the blur + noise benchmark (Table 2) on all three test sets.
* **Iteration count is a regulariser.** Without a prior, IBP *semi-converges*: at noise sigma=10/255 its PSNR peaks at the first iteration and then falls by 0.6 dB as it fits the noise.
* **More frames > better priors.** Multi-frame IBP with 16 registered frames gains +2.4 dB over single-frame IBP, and ECC registration (≈0.03-0.06 HR px error) costs only 0.02-0.04 dB versus the true shifts.
* **Diffusion trades PSNR for texture.** Its first x0-estimate is the best PSNR of any method in the convergence study (28.25 dB). The final sample is 1.65 dB lower but much sharper.

## Results

All numbers below were produced by the scripts in this repository on a
2-core CPU with no GPU. The deep models are therefore *small* and trained for
only a few thousand iterations (10–40 minutes each). Read them as a fair
comparison at equal, modest compute, not as reproductions of the papers'
numbers. `notebooks/train_on_colab.ipynb` retrains them at full size on a GPU.

### Table 1 – Standard benchmark (×4, bicubic kernel)

**Table 1. x4 SR, bicubic degradation, noise-free (8-bit LR)** - PSNR (dB) / SSIM on Y, 4-pixel border shaved

| Method | Family | Params | Set5 | Set14 | BSD100 | Urban100 (first 20) | s / img (Set14) |
|---|---|---:|---:|---:|---:|---:|---:|
| Bicubic | interpolation | - | 28.63 / 0.8138 | 26.22 / 0.7088 | 26.05 / 0.6721 | 23.06 / 0.6716 | 0.00 |
| Lanczos-4 | interpolation | - | 28.89 / 0.8202 | 26.37 / 0.7144 | 26.16 / 0.6772 | 23.19 / 0.6773 | 0.00 |
| IBP (Irani-Peleg) | classical iterative | - | 29.39 / 0.8292 | 26.86 / 0.7361 | 26.46 / 0.6984 | 23.56 / 0.7001 | 0.36 |
| IBP-adjoint (Landweber) | classical iterative | - | 29.36 / 0.8282 | 26.85 / 0.7355 | 26.45 / 0.6979 | 23.54 / 0.6994 | 5.19 |
| POCS | classical iterative | - | 29.36 / 0.8282 | 26.83 / 0.7352 | 26.45 / 0.6978 | 23.54 / 0.6992 | 8.42 |
| TV-MAP (HQS) | classical iterative | - | 30.10 / 0.8589 | 27.34 / 0.7500 | 26.73 / 0.7073 | 23.90 / 0.7241 | 3.57 |
| PnP-HQS + NLM | plug-and-play | - | 30.32 / 0.8634 | 27.45 / 0.7504 | 26.76 / 0.7065 | 24.16 / 0.7356 | 9.15 |
| PnP-HQS + FFDNet | plug-and-play | 136k | 29.52 / 0.8402 | 27.02 / 0.7383 | 26.58 / 0.7018 | 23.73 / 0.7143 | 6.39 |
| Plain CNN | deep feed-forward | 377k | 30.60 / 0.8697 | 27.71 / 0.7593 | 27.03 / 0.7170 | 24.23 / 0.7375 | 0.23 |
| DBPN, 1 stage | deep back-projection | 114k | 30.01 / 0.8538 | 27.25 / 0.7462 | 26.75 / 0.7074 | 23.84 / 0.7170 | 0.15 |
| DBPN, 4 stages | deep back-projection | 780k | **30.84 / 0.8757** | **27.83 / 0.7622** | **27.11 / 0.7196** | **24.34 / 0.7440** | 0.90 |
| USRNet (unfolded HQS) | deep unfolding | 241k | 30.08 / 0.8526 | 27.32 / 0.7435 | 26.77 / 0.7020 | 23.94 / 0.7199 | 2.21 |
| Residual diffusion (20 DDIM steps) | diffusion | 623k | 28.13 / 0.8036 | 26.06 / 0.6953 | 25.56 / 0.6523 | 23.07 / 0.6809 | 14.82 |

Images per set: Set5 5, Set14 14, BSD100 100, Urban100 20

Observations:
* **IBP / Landweber / POCS** converge to almost the same image. All three only enforce `Ax = y`, and only their speed differs: IBP needs 28 iterations, Landweber 200.
* **TV and PnP-NLM** are the best training-free methods. PnP-NLM recovers 67-86 % of the best network's gain over bicubic with no training at all, at ~9 s per image.
* **PnP + FFDNet** is weaker than PnP + NLM here. Its 136k-parameter denoiser trained for 18 minutes on CPU is a good *denoiser* (29.2 dB at sigma=25 vs 26.4 dB for NLM), but it generalises worse to the structured artefacts inside the HQS loop. DPIR's results rely on a far larger denoiser (DRUNet, 32M parameters).
* **Residual diffusion** has the lowest PSNR by design. It samples a plausible texture instead of averaging over all plausible ones. With this CPU-sized model, the texture is sometimes wrong as well as sharp (see the Urban100 crop above).

### Table 2 – Harder degradation (×4, Gaussian blur + noise)

Model-based methods are told the true kernel and noise level. DBPN and the
plain CNN were trained on bicubic data only and cannot be told about the
new degradation. That is the mismatch every feed-forward SR network faces
in the real world.

**Table 2. x4 SR, Gaussian blur sigma=1.6 + noise sigma=5/255** - PSNR (dB) / SSIM on Y, 4-pixel border shaved

| Method | Family | Params | Set5 | Set14 | BSD100 | s / img (Set14) |
|---|---|---:|---:|---:|---:|---:|
| Bicubic | interpolation | - | 27.69 / 0.7823 | 25.62 / 0.6782 | 25.56 / 0.6414 | 0.00 |
| Lanczos-4 | interpolation | - | 27.82 / 0.7850 | 25.70 / 0.6803 | 25.61 / 0.6426 | 0.00 |
| IBP (Irani-Peleg) | classical iterative | - | 28.30 / 0.7803 | 26.09 / 0.6871 | 25.83 / 0.6481 | 0.13 |
| IBP-adjoint (Landweber) | classical iterative | - | 28.24 / 0.7801 | 26.06 / 0.6873 | 25.81 / 0.6489 | 0.20 |
| POCS | classical iterative | - | 28.26 / 0.7938 | 26.12 / 0.6940 | 25.85 / 0.6538 | 4.84 |
| TV-MAP (HQS) | classical iterative | - | 28.94 / 0.8194 | 26.60 / 0.7107 | 26.14 / 0.6663 | 5.15 |
| PnP-HQS + NLM | plug-and-play | - | 28.92 / 0.8119 | 26.68 / 0.7091 | 26.10 / 0.6607 | 9.40 |
| PnP-HQS + FFDNet | plug-and-play | 136k | 28.47 / 0.8026 | 26.36 / 0.7047 | 26.07 / 0.6715 | 6.07 |
| Plain CNN | deep feed-forward | 377k | 29.05 / 0.8124 | 26.71 / 0.7068 | 26.21 / 0.6625 | 0.25 |
| DBPN, 1 stage | deep back-projection | 114k | 28.78 / 0.8097 | 26.46 / 0.7031 | 26.10 / 0.6622 | 0.16 |
| DBPN, 4 stages | deep back-projection | 780k | 29.17 / 0.8154 | 26.79 / 0.7083 | 26.25 / 0.6631 | 0.94 |
| USRNet (unfolded HQS) | deep unfolding | 241k | **29.25 / 0.8285** | **26.80 / 0.7199** | **26.35 / 0.6789** | 2.28 |

Images per set: Set5 5, Set14 14, BSD100 100

![Visual comparison under blur and noise](assets/visual_noise.png)

USRNet wins on all three sets, with the largest margin in SSIM (0.8285 vs 0.8154 for DBPN on Set5). The
classical solvers stay competitive because they are told the true kernel and noise level. DBPN degrades
less than one might expect, because a Gaussian with sigma=1.6 is close to the bicubic anti-aliasing filter it
was trained with. Moving further from that kernel widens the gap.

### Convergence

![Convergence curves](assets/convergence.png)

* **Left.** Classical solvers improve monotonically. IBP with the tuned step (2.0) is fastest, but starts to oscillate after ~60 iterations, so its tuned iteration count (28) matters. Landweber is slower but stable. The HQS methods (TV, PnP) start low because their first iterations apply a very strong prior (PnP starts below bicubic), and they finish highest. USRNet learned to reach the same quality in 4 stages instead of 24. For diffusion, the curve shows the x0-prediction at each DDIM step: its PSNR *falls* as detail is added.
* **Right.** Unregularised IBP on noisy input: with sigma=5/255 and 10/255 the best iterate is iteration 1-2, after which IBP fits the noise. The dashed lines show regularised PnP on the same inputs, which degrades much more gracefully.

![What the iterates look like](assets/iterations.png)

### Multi-frame super-resolution

**Multi-frame SR** - mean PSNR (dB) on Set5 + Set14, x4, Gaussian PSF sigma=1.2

| Method | Shifts | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---:|---:|---:|---:|---:|
| Bicubic (frame 0) | - | 26.79 | 26.79 | 26.79 | 26.79 | 26.79 |
| IBP (frame 0) | - | 27.30 | 27.30 | 27.30 | 27.30 | 27.30 |
| Shift-and-add | true | 25.24 | 25.43 | 25.52 | 25.55 | 25.58 |
| Shift-and-add | estimated | 25.24 | 25.44 | 25.50 | 25.56 | 25.58 |
| Multi-frame IBP | true | 27.30 | 28.86 | 29.36 | 29.62 | 29.69 |
| Multi-frame IBP | estimated | 27.30 | 28.86 | 29.32 | 29.60 | 29.67 |
| Multi-frame BTV | true | 27.01 | 28.15 | 28.51 | 28.75 | 28.87 |
| Multi-frame BTV | estimated | 27.01 | 28.15 | 28.47 | 28.70 | 28.82 |
| *Registration error (HR px)* | estimated | - | 0.031 | 0.061 | 0.045 | 0.048 |

![Multi-frame SR](assets/multiframe.png)

Frames are synthesised with random sub-pixel shifts of up to one LR pixel (x4, Gaussian PSF sigma=1.2). Shift-and-add
on its own is *worse* than bicubic. It recovers the samples of the blurred image `k * x` but does not
invert the blur, which is why it serves as the initialisation for the iterative solvers. Robust BTV
would pay off with registration outliers or moving objects. With clean translational bursts, the L2
data term of multi-frame IBP is the better model.

### Quality vs. run time

![Quality vs run time](assets/tradeoff.png)

Training curves of the deep models are in `assets/training.png` and `results/train_logs/`.

---

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/iterative-sr.git
cd iterative-sr
pip install -e .            # NumPy/OpenCV methods
pip install torch           # deep models (CPU build is fine)

python scripts/download_data.py           # Set5, Set14, BSD100, Urban100, BSDS200 (~60 MB)
isr list                                  # all 13 methods
isr eval data/test/Set14/img_014.png --methods bicubic ibp tv pnp_ffdnet usrnet --out-dir out/
isr upscale my_small_photo.png -o my_photo_x4.png --method pnp_ffdnet
```

The trained checkpoints (`checkpoints/*.pt`, 6 files, ≈ 12 MB) are part of
the repository, so every method works right after cloning.

### Python API

```python
from isr.degradation import Degradation, gaussian_kernel
from isr.classical import ibp, pocs, tv_sr, pnp_sr
from isr.io import imread, modcrop
from isr.metrics import psnr

x  = modcrop(imread("data/test/Set5/img_002.png"), 4)
op = Degradation(scale=4, kernel=gaussian_kernel(4, 1.6), noise_sigma=5 / 255)
y  = op(x, rng=0)                              # simulate the LR observation

sr = pnp_sr(y, op, denoiser="nlm")             # plug-and-play with non-local means
print(psnr(sr, x, shave=4))

# every iterative solver accepts a callback(iteration, estimate)
trace = []
ibp(y, op, iters=50, callback=lambda it, est: trace.append(psnr(est, x, 4)))
```

## Reproducing everything

```bash
python scripts/download_data.py
python scripts/tune_classical.py               # hyper-parameters on held-out training images
for m in ffdnet dbpn4 dbpn1 plain usrnet diffusion; do
    python scripts/train.py --model $m --threads 1   # CPU presets (add --profile gpu on a GPU)
done
python scripts/benchmark.py --setting bicubic --workers 2
python scripts/benchmark.py --setting gauss_noise --datasets Set5 Set14 BSD100 --workers 2 \
    --methods bicubic lanczos ibp ibp_adjoint pocs tv pnp_nlm pnp_ffdnet plain_cnn dbpn_t1 dbpn_t4 usrnet
python scripts/exp_convergence.py
python scripts/exp_multiframe.py
python scripts/make_report.py                  # tables -> results/tables.md, plots -> assets/
python scripts/make_figures.py                 # visual comparisons -> assets/
pytest -q                                      # 26 tests
```

The raw per-image results are committed in `results/`. Raw numbers back
every figure and table.

## Evaluation protocol

* **Degradation.** LR images are synthesised with `isr.degradation.Degradation`:
  blur with `k`, keep every 4th pixel (pixel-centre aligned), add Gaussian noise,
  then **quantise to 8 bits** like a saved PNG. With the bicubic kernel this
  closely matches MATLAB `imresize` (our bicubic baseline: 28.63 dB on Set5 vs.
  28.42 dB commonly reported). Numbers are *not* directly comparable to published
  tables, which use MATLAB's exact implementation.
* **Metrics.** PSNR and SSIM on the Y channel (ITU-R BT.601) with a 4-pixel border
  shaved, the convention used by SR papers. `--lpips` adds LPIPS when the
  `lpips` package and its AlexNet weights are available. They could not be
  downloaded in the environment that produced these results, so no LPIPS
  column is reported.
* **No test-set tuning.** Classical hyper-parameters were grid-searched on 10
  held-out BSDS500 *training* images (`results/tuning.json`); the deep models
  were trained on the other 190. BSD100 is the BSDS300 *test* split, so it is
  disjoint from both.
* **Timing.** Single CPU thread per image (`--workers 2` runs two images in parallel).

## Repository layout

```
isr/
  degradation.py      forward operator A = D_s K, exact adjoint, kernels
  fft.py              closed-form FFT solution of the HQS data step (NumPy)
  metrics.py, io.py   PSNR / SSIM (Y channel), image I/O
  denoisers.py        TV, NLM, BM3D, FFDNet - priors for plug-and-play
  methods.py          registry: one call signature for all 13 methods
  cli.py              `isr` command-line tool
  classical/
    interp.py         nearest / bilinear / bicubic / Lanczos
    ibp.py            Irani-Peleg IBP and Landweber iteration
    pocs.py           block-sequential POCS (exact, vectorised)
    hqs.py            HQS solver: TV-MAP and plug-and-play
    multiframe.py     burst simulation, ECC registration, shift-and-add, MF-IBP, MF-BTV
  deep/
    common.py         batched FFT data step in PyTorch
    models.py         plain CNN and DBPN (learned back-projection)
    usrnet.py         deep unfolding network (unrolled HQS + hyper-network)
    diffusion.py      residual conditional diffusion with DDIM sampling
    ffdnet.py         noise-level-aware denoiser used by PnP
    data.py           on-the-fly patch sampling and degradation
scripts/              download, train, tune, benchmark, experiments, report
tests/                26 unit tests (adjointness, FFT solver, convergence, shapes)
docs/theory.md        derivations and references
notebooks/            Colab notebook for GPU training
checkpoints/          trained CPU-size models
results/              raw CSV/JSON results and generated tables
assets/               figures used in this README
```

## Limitations and possible extensions

* **Small compute.** The networks have 0.1-0.8 M parameters and were trained for 3k-8k iterations on 190 BSDS images with one CPU thread. Published DBPN/USRNet use 10-70x larger models, DIV2K (800 2K images) and around a million GPU iterations. Their absolute numbers are 1-2 dB higher. The *relative* comparisons here (feedback vs. none, unfolded vs. feed-forward, prior vs. no prior) are the point.
* **Urban100** is evaluated on its first 20 images to keep CPU time manageable. `python scripts/benchmark.py --datasets Urban100` runs all 100.
* **No perceptual metric.** LPIPS could not be computed offline. Run the benchmark with `--lpips` where the AlexNet weights can be downloaded, which matters most for judging the diffusion model.
* **Synthetic degradations.** Real cameras add demosaicing, compression and unknown blur. Natural next steps:
  * blind kernel estimation, feeding USRNet or PnP
  * real burst data for the multi-frame pipeline (e.g. the BurstSR dataset)
  * ×2/×3 deep models; the classical code already supports any integer scale
  * a larger diffusion model trained with `--profile gpu`

## References

The main papers are listed in [docs/theory.md](docs/theory.md#references). Test images: Set5
(Bevilacqua et al. 2012), Set14 (Zeyde et al. 2010), BSD100 (Martin et al. 2001),
Urban100 (Huang et al. 2015), obtained from the
[SelfExSR repository](https://github.com/jbhuang0604/SelfExSR); training images:
[BSDS500](https://github.com/BIDS/BSDS500). The datasets are not redistributed
here; `scripts/download_data.py` fetches them.

## License

MIT, see [LICENSE](LICENSE).
