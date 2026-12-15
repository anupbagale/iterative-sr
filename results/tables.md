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
