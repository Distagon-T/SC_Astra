<p align="right">
  🌐 <b>Language / 语言</b>: <b>English</b> | <a href="README_CN.md">简体中文 (Chinese)</a>
</p>

# ✦ SC_Astra — Open-Source Deep-Sky AI Suite for Siril 1.4

**Linear processing update**　The [StarX and NoiseX panels](docs/FieldNet.md) work independently on RGB and mono Ha, SII and OIII. In the pipeline, select StarX and NoiseX to separate stars first and denoise the starless image. Preview once, enable recomposition and adjust the shrink slider. Exported stars retain their original strength. Earlier benchmarks apply only to the named models.

<p align="center">
  <b>Full-Stack Open-Source Deep-Learning Astrophotography Suite for Siril 1.4 (Narrowband & Broadband LRGB)</b><br/>
  Spatially-Variant PSF Deconvolution (BlurX) • Sensor-Physics Denoising (NoiseX) • Gaia-Supervised Star Removal (StarX) • NebulaGlass AI Studio
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v4.0.0-00e5ff?style=flat-square" alt="Version"/>
  <img src="https://img.shields.io/badge/Siril-1.4.x_Native_Python-38bdf8?style=flat-square" alt="Siril"/>
  <img src="https://img.shields.io/badge/Acceleration-NVIDIA_CUDA_FP16_%7C_Apple_M1--M4_MPS_%2F_CoreML-7c4dff?style=flat-square" alt="Acceleration"/>
  <img src="https://img.shields.io/badge/Training_Scale-1%2C865_FITS_%7C_400%2C400%2B_Tiles-00e676?style=flat-square" alt="Scale"/>
  <img src="https://img.shields.io/badge/UI_Languages-English_%7C_%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-38bdf8?style=flat-square" alt="Languages"/>
  <img src="https://img.shields.io/badge/License-GPL--3.0--or--later-f59e0b?style=flat-square" alt="License"/>
</p>

**SC_Astra** is a 100% open-source deep-learning astrophotography workstation built natively for **Siril 1.4** across **Windows (NVIDIA CUDA / DirectML / CPU)** and **macOS Apple Silicon (`M1 / M2 / M3 / M4` Metal MPS & CoreML ANE)**. Originally engineered around monochrome cooled CMOS narrowband imaging (**ZWO ASI294MM Pro / Sony IMX492**, `Ha 656.3nm` / `OIII 500.7nm` / `SII 672.4nm` / `SHO` / `HOO`), SC_Astra v4 scales seamlessly across **universal monochrome stacks and broadband `L / R / G / B / RGB` astrophotography**:

- **✦ `BlurXTerminator` (`BlurXNet`, 13.44M params)**: Fits a spatially-variant `3×3` elliptical Moffat PSF field across the frame to correct off-axis coma, trefoil, and guiding elongation, tighten bloated `OIII` filter halos, and recover crisp Bok globules and dust pillars with an asymmetric dark-ringing ("panda-eye") guard. Includes **Broadband `L / R / G / B / RGB` Polychromatic Star-FWHM Alignment** (converging R/G/B star profiles to the sharpest channel to eliminate blue/violet chromatic fringes while preserving true `B–V` blackbody star colors) plus an embedded **11-channel interactive reference & 1-click preset matrix**.
- **★ `StarXTerminator v5` (`StarXNetV2`, 23.36M params)**: StarNetV2-inspired 4-channel conditioned (`[stretched_img, macro_bg_64px, local_shelf_contrast, channel_code]`) full-context `PyramidHaloContextBlock` network trained with an 8-scale astronomical perceptual cGAN + 88 physically star-free Far-IR thermal dust FITS (`IRIS / AKARI / Planck`). Eliminates both MTF-compressed star "measles" on bright `Ha` emission curtains and `300 px` eccentric narrowband dielectric filter reflection ghost disks without dark punch-out craters—surpassing official Open-Source StarNet across all 6 channels (`Ha, OIII, SII, R, G, B`) by **`+7.88 dB` mean PSNR (`+5.78` to `+9.35 dB`)** while automatically exporting `stars_<stem>.fit` (`Linear` $S = I - N$ or `Unscreen` $S = (I - N)/(1 - N)$) and embedding a **9-row 6-channel interactive reference matrix**.
- **◆ `NoiseXTerminator` (`NoiseXNet`, 20.95M params)**: Conditioned on empirical Sony IMX492 OEM quantum efficiency curves, Gain-120 HCG read-noise step physics, star-preserving Random Telegraph Signal (RTS) warm-pixel pre-filtering, and `2× Drizzle` spatially-correlated noise modeling—eliminating mottled "orange-peel" noise while preserving ultra-faint `OIII` outer shells and `SII` shock filaments. Includes **Broadband `L / R / G / B` wavelength priors & 3-Channel `RGB` Luminance–Chrominance (`Rec.709 Y/Cb/Cr`) Decoupled Denoising** (`chroma_denoise`, including a `Chroma-Only` 100%-luma mode) that erases OSC/Drizzle green-magenta-blue color blotches with zero SPCC background color shift and 100% `B–V` star-color retention, plus an embedded **10-channel interactive reference matrix**.
- **▶ `NebulaGlass AI Studio v4` Workstation UI**: A Retina/HiDPI-crisp 5-tab PyQt6 workstation featuring an **interactive Before/After draggable split-curtain viewport**, **`3×` twin nearest-neighbor pixel loupe**, **live 72-bin logarithmic MTF histogram sparkline**, **wavelength-coded telemetry HUD**, **suffix-routed multi-file Batch Processor**, **3 observatory themes** (`Deep Obsidian`, `Night-Vision Red`, `Starlight White`), and **1-click live `🌐 EN / 中文` UI switching**.

---

## Table of Contents

1. [NebulaGlass AI Studio v4 Live UI Gallery](#1-nebulaglass-ai-studio-v4-live-ui-gallery)
2. [How SC_Astra Was Engineered (Architecture, Neural Design & Sensor Physics)](#2-how-sc_astra-was-engineered-architecture-neural-design--sensor-physics)
3. [How the Models Were Trained (4-Stage 1,865-FITS Corpus, Losses & 6 Anti-Overfitting Safeguards)](#3-how-the-models-were-trained-4-stage-1865-fits-corpus-losses--6-anti-overfitting-safeguards)
4. [Quantitative Benchmarks & Visual Comparisons (vs Siril 1.4.6 / NASA / Gaia / RC Astro)](#4-quantitative-benchmarks--visual-comparisons-vs-siril-146--nasa--gaia--rc-astro)
5. [Installation & Usage Guide (Windows CUDA & macOS Apple Silicon M1–M4)](#5-installation--usage-guide-windows-cuda--macos-apple-silicon-m1m4)
6. [Fine-Tuning & Reproducing Training on Your Own FITS Stacks](#6-fine-tuning--reproducing-training-on-your-own-fits-stacks)

---

## 1. NebulaGlass AI Studio v4 Live UI Gallery

Launching **`SC_Astra_Studio_EN`** (or any SC_Astra script from Siril 1.4's **`Scripts`** menu) opens **`NebulaGlass AI Studio v4`**. Non-Chinese operating systems automatically boot in **English**, and you can toggle between **English** and **Chinese** live at any moment via the top-right **`🌐 EN / 中文`** button:

| 🌌 Deep Obsidian Theme (`BlurX` + 11-Channel Reference Matrix) | ◆ `NoiseX` RGB Luma–Chroma Decoupled Denoiser (`Y/Cb/Cr` + 10-Row Reference) |
| :---: | :---: |
| ![SC_Astra English Obsidian UI](docs/images/nebula_glass_ui_en_obsidian.png) | ![SC_Astra NoiseX RGB UI](docs/images/nebula_glass_ui_noisex_rgb_en.png) |
| **▤ Suffix-Routed Multi-File Batch Processor (`*_Ha / *_OIII / *_L / *_RGB`)** | **🔴 Night-Vision Red Theme (Zero Blue-Light Observatory Mode)** |
| ![SC_Astra English Batch UI](docs/images/nebula_glass_ui_en_batch.png) | ![SC_Astra Night-Vision Red UI](docs/images/nebula_glass_ui_night_red.png) |

---

## 2. How SC_Astra Was Engineered (Architecture, Neural Design & Sensor Physics)

Generic natural-image restoration networks fail catastrophically on 32-bit linear astronomical FITS data—causing crushed dynamic range, tile boundary seams, dark deconvolution rings around bright stars, and plastic-looking smeared nebulae. **SC_Astra** is architected from astrophysical first principles and wired directly into Siril 1.4's shared-memory Python IPC (`sirilpy`).

### 2.1 Modular Repository Layout

```text
SC_Astra/
├── rc_astro_siril/                 # Core astrophysics, neural architectures & cross-platform inference package
│   ├── sensor_physics.py           # Sony IMX492 (ASI294MM Pro) OEM QE curve, FITS telemetry, RTS clean, MAD noise map
│   ├── mtf_tiling.py               # <1e-6 invertible MTF stretch, bright-core guard & 2D Raised-Cosine Hann tiling
│   ├── psf_estimator.py            # 3×3 spatially-variant elliptical Moffat PSF + coma + OIII filter halo fitter
│   ├── architectures.py            # BlurXNet (13.44M) / NoiseXNet (20.95M) / StarXNet (21.33M) pure-PyTorch NAFNets
│   ├── processors.py               # CUDA FP16 / Apple M1–M4 Metal MPS / CoreML GPU+ANE inference & hot weight cache
│   ├── batch_runner.py             # Trailing-suffix (*_Ha/*_OIII/*_L/*_R/*_G/*_B) router + Universal fallback batch engine
│   ├── i18n.py                     # Bilingual EN/ZH engine (locale auto-detection, persistent prefs & preset mapping)
│   └── studio_ui.py                # NebulaGlass AI Studio v4 PyQt6 workstation (5 tabs, split curtain & 3× twin loupe)
├── siril_plugins/                  # 5 production plugin entry points registered directly in Siril 1.4 [Scripts]
│   ├── SC_Astra_Studio_EN.py       # 1-Click English Edition Studio launcher (forces English UI in Siril & CLI)
│   ├── RC_Astro_Narrowband_Suite.py  # 5-tab flagship Studio + 1-Click Golden Pipeline (BXT -> SXT -> NXT)
│   ├── RC_BlurXTerminator.py       # Standalone Deconvolution plugin + headless CLI / Siril pyscript entry
│   ├── RC_StarXTerminator.py       # Standalone Star Removal plugin + automatic stars_<stem>.fit export
│   └── RC_NoiseXTerminator.py      # Standalone Denoiser plugin + IMX492 RTS / Drizzle narrowband presets
├── training/                       # Open-data harvesters, GPU physical forward degradation & v1–v4 training pipeline
│   ├── fetch_*.py                  # Automated FITS fetchers (NASA HST/JWST, ESA Gaia DR3, Sharpless, Amateur, RC Pairs)
│   ├── build_*_bank.py             # Target-level disjoint split & multi-domain tile bank compilers
│   ├── forward_degradation.py      # Real-time GPU physical forward degradation (PSF/coma/halos/Poisson-HCG/Drizzle/RTS)
│   ├── losses.py                   # Astronomical domain losses (Charbonnier + Multi-Scale Grad + rFFT + Ring + Flux)
│   ├── train_all_models.py         # v1–v3 physics pre-training & dynamic-axis ONNX export
│   └── train_v4_regularized.py     # v4 6-fold anti-overfitting distillation & WiSE-FT weight-space Pareto ensemble
├── tests/                          # Unit tests, EN/ZH UI tests, live Siril 1.4.6 CLI integration & benchmark suites
├── models/                         # Evaluation JSON reports (6 pre-trained v4 .pt/.onnx weights hosted on Releases v4.0.0)
├── docs/images/                    # Live UI screenshots (English & Chinese) and quantitative benchmark plots
├── download_weights.py             # 1-command GitHub Releases weight downloader with SHA-256 integrity verification
├── install_to_siril.py             # Cross-platform (Win/Mac/Linux) non-destructive Siril config.1.4.ini installer
└── install_mac_m_series.sh         # 1-command macOS Apple Silicon (M1–M4) setup & Metal MPS / CoreML verification
```

### 2.2 ZWO ASI294MM Pro (Sony IMX492) Sensor Physics Modeling

`rc_astro_siril/sensor_physics.py` queries empirical Sony IMX492 monochrome quantum efficiency curves directly from Siril's official SPCC sensor database (with an exact built-in lookup fallback):
- **Empirical Narrowband QE & Header Telemetry**: `OIII (500.7 nm) = 88.9%`, `Ha (656.28 nm) = 78.6%`, `SII (672.4 nm) = 75.4%`, parsing `INSTRUME`, `FILTER`, `GAIN`, `XBINNING`, `XPIXSZ`, `EXPTIME`, and `STACKCNT`.
- **Dual-Binning & Gain-120 HCG Step**: Accurately models both default `Bin2 (4.63 µm, 14-bit)` and unlocked `Bin1 (2.315 µm, 12-bit)` modes, capturing the High Conversion Gain (`Gain >= 120`) read-noise drop from `3.8 e⁻` down to `1.8 e⁻` (`1.3 e⁻` at high gain).
- **Gradient-Immune Local Noise Field (`estimate_local_noise_map`)**: Uses high-pass residual Median Absolute Deviation (MAD) across spatial blocks together with a smooth `snr_gate` so bright emission nebula gradients never bias background $\sigma(x,y)$ estimation.
- **Star-Preserving RTS Warm-Pixel Pre-Filter (`clean_rts_warm_pixels`)**: Targets residual 1–2 px Random Telegraph Signal (RTS) warm pixels common in long narrowband CMOS stacks—removing `>= 90%` of RTS outliers while guaranteeing `< 1e-6` peak error on sharp `FWHM = 1.7 px` stars (zero stellar clipping).

### 2.3 `< 1e-6` Invertible MTF Transform & Zero-Seam Hann Tiling (`mtf_tiling.py`)

Because `99%` of linear deep-sky FITS signal resides inside `[0.0005, 0.03]`, feeding raw linear floats into a CNN starves faint outer shells of gradient resolution. SC_Astra transforms linear images through the **closed-form invertible Midtones Transfer Function (MTF)**:

$$
\mathrm{MTF}(x;\, m) = \frac{(m - 1)\,x}{(2m - 1)\,x - m}, \qquad
\mathrm{MTF}^{-1}(y;\, m) = \mathrm{MTF}(y;\, 1 - m)
$$

- **Exact Float32 Round-Trip (`< 1.0 × 10⁻⁶` max error)**: Per-channel $m$ stretches linear frames to `target_median = 0.20` with an automatic **Anti-Saturation Core Guard** for bright nebula cores (capping pixels above `0.92` to `< 1%` before neural inference), then inverts results back to the original 32-bit/16-bit linear photometric scale. Already-stretched images (`median >= 0.12`) bypass auto-stretch automatically.
- **Zero-Seam 2D Raised-Cosine Hann Tiling (`tiled_inference`)**: Arbitrary odd frame dimensions (e.g., `8288×5644`, `4144×2822`) are reflection-padded, processed in `Batch=4` `512×512` tiles (`96–128 px` overlap), and blended via a strict **Partition-of-Unity 2D Raised-Cosine Hann window** (`< 1e-6` boundary error).

### 2.4 Three Physics-Conditioned NAFNet Neural Architectures (`architectures.py`)

All three networks build upon **NAFNet** (Nonlinear Activation Free gated residual blocks: `LayerNorm2d` + Depthwise `3×3` Conv + multiplicative `SimpleGate` + `PixelShuffle(2)` upsampling), replacing `AdaptiveAvgPool2d` in Simplified Channel Attention with pure tensor reduction `x.mean(dim=(2, 3), keepdim=True)` for **100% compatibility across PyTorch CUDA, Apple Metal MPS, and dynamic-shape ONNX**:

| Model | Parameters | Backbone (`width` / `enc` / `mid` / `dec`) | Physics Conditioning Input (`in_ch`) | Domain Architecture & Photometric Guards |
| :--- | :---: | :---: | :--- | :--- |
| **`BlurXNet`** | **13.44 M** | `32` / `(2,3,4,6)` / `4` / `(2,2,2,2)` | **7 ch**: `[img, norm_fwhm_maj, norm_fwhm_min, cos2θ, sin2θ, norm_target_fwhm, halo_adj]` | Continuous log-FWHM encoding across `1.5–10.5 px` (Bin1 & Bin2); local `15×15 P10` background floor guard prevents dark star rings; RGB polychromatic star-FWHM alignment |
| **`NoiseXNet`** | **20.95 M** | `40` / `(2,3,4,6)` / `4` / `(2,2,2,2)` | **4 ch**: `[img, sigma_map, snr_gate, filter_code_map]` | Filter-wavelength & local-$\sigma$ adaptive denoising with high/low-frequency separated `Detail` micro-structure reinjection |
| **`StarXNetV2`** | **23.36 M** | `32` / `(2,3,4,5)` / `4` / `(2,2,2,2)` + **2× Pyramid Halo Context** | **4 ch**: `[img, macro_bg_64px, local_shelf_contrast, channel_code]` | Full-tile `1/16 + 1/32 + 1/64 + global` `PyramidHaloContextBlock` captures `60–320 px` eccentric filter ghost disks & blooming aureoles; anisotropic structure-tensor filament guard (`coherence > 0.62`) + 5-level $C^\infty$ lower-envelope healer guarantees zero measles & zero dark craters |

### 2.5 Cross-Platform Acceleration & Siril 1.4 Integration (`processors.py` & `siril_plugins/`)

- **Windows NVIDIA CUDA**: `torch.amp.autocast("cuda", dtype=torch.float16)` + `Batch=4` + mtime-indexed hot `_MODEL_CACHE`, delivering `~0.5–0.8s` interactive ROI previews.
- **macOS Apple Silicon (`M1 / M2 / M3 / M4`)**:
  1. **Native PyTorch Metal `MPS` (Primary)**: Sets `PYTORCH_ENABLE_MPS_FALLBACK=1`, detects exact Apple Silicon chip model via `sysctl`, dynamically probes `MPS FP16` autocast (gracefully falling back to `MPS FP32` on older macOS builds), and safely loads weights via `map_location="cpu" -> .to("mps")`.
  2. **Lightweight ONNX `CoreMLExecutionProvider` (Zero-PyTorch Option)**: Automatically schedules **Apple GPU + 16-Core Neural Engine (ANE)** via `MLComputeUnits="ALL"`.
- **Siril 1.4 Shared-Memory IPC & Single-Instance Lifecycle**: Zero-copy viewport reads/writes via `sirilpy`, atomic `siril.undo_save_state(...)` inside `with siril.image_lock():` for native `Ctrl+Z` undo, Siril C star-finder integration (`siril.get_image_stars()`), default `Close After Apply` pipe release, and a `QLocalServer` single-instance guard that prevents duplicate script windows from stacking up.

---

## 3. How the Models Were Trained (4-Stage 1,865-FITS Corpus, Losses & 6 Anti-Overfitting Safeguards)

All v4 production weights were trained end-to-end on a local **NVIDIA GeForce RTX 2080 Ti (11 GB VRAM)** (`PyTorch 2.14.1+cu126` mixed-precision AMP) and evaluated on strictly target-disjoint held-out test sets.

### 3.1 Four-Stage Dataset Scaling (`1,865` Validated FITS / `400,400+` Supervised Tiles)

| Stage | Added Open / Observational Data Sources & Sky Coverage | Cumulative Validated FITS | Cumulative Training Tiles | Key Capability Milestone |
| :---: | :--- | :---: | :---: | :--- |
| **v1 Baseline** | High-SNR narrowband emission nebula masters + ASI294MM synthetic stacks | 40+ | ~60,000 | End-to-end 3-tool pipeline & `< 1e-6` invertible MTF linear inference |
| **v2 NASA + Gaia** | **67 Northern & Southern Nebulae** + Official **NASA HST/JWST** (`92` FITS) + **ESA Gaia DR3** astrometric cross-validation (`64` fields) | 220+ | ~150,000 | Space-telescope diffraction-limited priors; **`89.03%`** Gaia DR3 star recall |
| **v3 RC-Scale** | **180 Sharpless Narrowband Nebulae**, **160 Galaxies & Clusters**, **140 Globular Clusters / Dark & Reflection Nebulae** + expanded NASA space masters (**815 unique deep-sky objects**) | 1,161 | 301,200 | Commercial-scale object diversity; **`94.74%`** compact galaxy core flux retention during star removal |
| **v4 Amateur + RC Paired** | **`280` community monochrome cooled-CMOS `.fits`** (MOANA/CDK14/Zenodo across 51 targets: 128 master stacks + 76 real `1-sub vs 3-sub` `Noise2Noise` narrowband pairs) + **`212` pairs (`424` `.fits`) of sub-pixel registered & photometrically calibrated genuine RC Astro Before/After FITS** (30 targets) | **1,865** | **400,400+** | 6-fold anti-overfitting distillation + `WiSE-FT` Pareto ensemble; major gains on **30 unseen held-out RC Astro full frames** with generalization gap $\le +0.15\text{ dB}$ |

### 3.2 Real-Time GPU Physical Forward Degradation (`training/forward_degradation.py`)

Rather than memorizing static image crops, high-SNR clean masters reside in RAM/VRAM while the GPU synthesizes fresh physical degradations at every training step:
- **BlurX Forward Model**: Spatially-varying elliptical Moffat kernels (`FWHM ∈ [1.5, 10.5] px`, orientation $\theta \in [0, \pi)$, off-axis coma tails, concentric `OIII` interference filter reflections) paired with exact 7-channel PSF conditioning maps.
- **NoiseX Forward Model**: Sony IMX492 QE photon scaling + **Poisson shot noise + Gain-120 HCG Gaussian read noise + `2× Drizzle` spatial correlation kernel + 1–2 px RTS warm pixels**, blended in v4 with real multi-sub `Noise2Noise` amateur CMOS pairs.
- **StarX Forward Model**: Gaia-distributed Moffat stellar fields, 4/8-vane diffraction spikes, and giant `OIII` halos composited onto starless emission nebulae and galaxies, plus high-contrast compact `HII` knot negative examples so the network distinguishes stars from compact nebular knots and galaxy nuclei.

### 3.3 Astrophysical Domain Loss Functions (`training/losses.py`)

All models replace blurry pure-MSE training with **Charbonnier, Multi-Scale Spatial Gradients, FP32 Log-Amplitude 2D rFFT Frequency Loss**, and domain-specific photometric constraints:

- **BlurXLoss** (Asymmetric Dark-Ringing Suppression + $8\times 8$ Local Flux Conservation):
  $$\mathcal{L}_{\text{BXT}} = \mathcal{L}_{\text{Charb}}^{(w_{\text{star}})} + 0.35\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.08\,\mathcal{L}_{\text{rFFT}} + 1.50\,\mathcal{L}_{\text{ring}}^{\text{asym}} + 0.25\,\mathcal{L}_{\text{flux}}^{8\times 8}$$
  where $\mathcal{L}_{\text{ring}}^{\text{asym}}$ penalizes negative undershoots (`pred < target - 0.003`) inside a `9×9` dilated stellar moat at `5×` weight, eliminating deconvolution "panda-eye" dark rings at the root.
- **NoiseXLoss** (Filament Preservation + Zero Sky-Background Drift):
  $$\mathcal{L}_{\text{NXT}} = \mathcal{L}_{\text{Charb}} + 0.30\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.06\,\mathcal{L}_{\text{rFFT}} + 0.30\,\mathcal{L}_{\text{DC}}^{16\times 16}$$
- **StarXLoss** (Halo/Spike Erasure + Anti-Pockmark Penalty + Nebular Identity):
  $$\mathcal{L}_{\text{SXT}} = \mathcal{L}_{\text{Charb}}^{(1 + 7.5 w_{\text{star}} + 1.5 w_{\text{free}})} + 0.35\,\mathcal{L}_{\nabla}^{(1\times, 2\times)} + 0.05\,\mathcal{L}_{\text{rFFT}} + 1.50\,\mathcal{L}_{\text{resid}} + 0.80\,\mathcal{L}_{\text{pockmark}}$$

### 3.4 Six Anti-Overfitting Safeguards & `WiSE-FT` Ensemble (`training/train_v4_regularized.py`)

1. **Target-Level Disjoint Splits (`0.0%` Spatial or Object Leakage)**: `train / val / test` splits are partitioned strictly by astronomical target ID. Each `Batch=16` mixes **11/16 physics + community masters + 3/16 genuine RC Astro pairs** (plus **2/16 real `Noise2Noise` sub-exposure pairs** for `NoiseX`).
2. **Linearly-Scaled Stochastic Depth (`DropPath`, `max_rate = 0.07`)**: Zero extra parameters and zero runtime/ONNX overhead.
3. **Exact $D_4$ Dihedral Lie-Group 8× Equivariant PSF Augmentation + Monotonic Gamma Jitter**: Flips and transposes simultaneously transform `BlurXNet`'s elliptical PSF orientation channels ($\sin 2\theta \mapsto -\sin 2\theta$ under X/Y reflection; $\cos 2\theta \mapsto -\cos 2\theta$ under transpose), combined with `256 -> 160 px` sub-crops and joint $\gamma \in [0.92, 1.09]$ exposure jitter.
4. **Decoupled `AdamW` (`wd = 1.5e-4`) + `L2-SP` Prior Anchoring** ($\lambda_{\text{SP}}\|\theta - \theta_{\text{v3}}\|_2^2$, $\lambda_{\text{SP}} = 0.015$) + `EMA (0.996)` to prevent catastrophic forgetting of v3 space-telescope priors.
5. **Dual-Domain Validation Monitoring**: Tracks `Train_Probe`, `Val_Physics_Amateur`, and `Val_Real_RC_Astro` jointly at every validation checkpoint.
6. **Post-Training `WiSE-FT` Weight-Space Pareto Ensemble** (Wortsman et al., CVPR 2022): Sweeps $\theta(\alpha) = (1 - \alpha)\,\theta_{\text{v3}} + \alpha\,\theta_{\text{v4,EMA}}$ to maximize real-world generalization without regressing on physical benchmarks:

| v4 Model | Params | v4 Steps / Time (RTX 2080 Ti) | Total Tiles Seen | Optimal `WiSE-FT` $\alpha$ | `Train - Val` Overfit Gap (Lower = Safer) | Held-Out Physics Val (v3 → v4) | Held-Out RC Astro Val (v3 → v4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BlurXNet`** | 13.44 M | 2,000 steps / 14.2 min | 132,400 | `1.00` | **`+0.15 dB`** | `32.64 → 32.66 dB` | `30.87 → 36.75 dB` (**`+5.88 dB`**) |
| **`StarXNet`** | 21.33 M | 3,200 steps / 26.5 min | 151,600 | `1.00` | **`-3.96 dB`** | `35.17 → 36.13 dB` | `44.31 → 45.25 dB` (**`+0.94 dB`**) |
| **`NoiseXNet`** | 20.95 M | 1,000 steps / 12.9 min | 116,400 | `0.75` | **`-4.42 dB`** | `43.05 → 42.86 dB` | `36.41 → 38.59 dB` (**`+2.18 dB`**) |

> Note: Negative `Train - Val` gaps indicate that clean held-out validation frames score even higher than heavily augmented + `DropPath`-perturbed training probes, confirming **zero overfitting**.

---

## 4. Quantitative Benchmarks & Visual Comparisons (vs Siril 1.4.6 / NASA / Gaia / RC Astro)

### 4.1 Head-to-Head vs Native Siril 1.4.6 Algorithms

| Task | Best Native Siril 1.4.6 Tool | **SC_Astra v4 (Ours)** | Measured Gain |
| :--- | :--- | :--- | :--- |
| **Blind Deconvolution & Star Rounding** (`SII` elongated stars) | `makepsf stars + rl -tv`: ellipticity `0.231 → 0.240`, FWHM `3.89 → 3.90 px`, PSNR `30.85 dB` | **`SC_Astra BlurX`**: ellipticity reduced to **`0.088`**, FWHM tightened to **`2.56 px`**, PSNR **`33.10 dB`**, `34%` lower background noise | **`2.7×`** aberration reduction, **`+2.25 dB`** PSNR |
| **Narrowband High-Fidelity Denoising** (`HST IC434`) | `denoise -da3d (NL-Bayes + DA3D)`: PSNR `32.44 dB`, noise reduction `1.83×`, structural corr `0.9802` | **`SC_Astra NoiseX`**: PSNR **`36.72 dB`**, noise reduction **`8.40×`**, structural corr **`0.9925`**, `-38%` P99 RTS/clump error | **`+4.27 dB`** PSNR, **`4.6×`** cleaner background |
| **Out-of-the-Box Flux-Conserving Star Removal** (`Ha IC1805`) | No built-in StarNet; native morphological baseline leaves `51.2%` halo residual, `89.9%` edge fidelity, `27.90 dB` | **`SC_Astra StarX`**: self-contained, halo residual reduced to **`38.3%`**, **`94.5%`** edge fidelity, **`28.72 dB`**, auto-exports `stars_*.fit` | **`+4.6%`** edge fidelity + exact star layer export |

| BlurX vs Siril RL-TV Deconvolution | NoiseX vs Siril NL-Bayes+DA3D Denoising |
| :---: | :---: |
| ![BlurX vs Siril RL](docs/images/vs_siril_1_deconv_blurx_vs_rl.png) | ![NoiseX vs Siril NL-Bayes](docs/images/vs_siril_2_denoise_noisex_vs_nlbayes.png) |

| StarX vs Native Siril Star Removal | End-to-End SHO Hubble Palette Master Comparison |
| :---: | :---: |
| ![StarX vs Siril Native](docs/images/vs_siril_3_starx_vs_siril_native.png) | ![SHO Master Dashboard](docs/images/vs_siril_4_sho_master_dashboard.png) |

### 4.2 Held-Out Genuine RC Astro Full-Frame Pairs, Amateur 300s Subs & Official ESA Gaia DR3

- **30 Unseen Held-Out Genuine RC Astro Full-Frame Pairs**:
  - `BlurX` (13 frames): **`+5.45 dB`** gain over v3 (`28.56 → 34.02 dB`), **`96.78%`** structural correlation
  - `StarX` (8 frames): **`+2.24 dB`** gain over v3 (`38.66 → 40.90 dB`), **`99.09%`** structural correlation
  - `NoiseX` (9 frames): **`+1.36 dB`** gain over v3 (`37.60 → 38.96 dB`), **`96.49%`** structural correlation
- **18 Unseen Community Amateur 300s Narrowband Single-Sub Test**: **`+6.20 dB`** net PSNR improvement (`19.60 → 25.80 dB`).
- **Official ESA Gaia DR3 Astrometry & Galaxy Core Retention**: **`89.03%`** mean Gaia DR3 star recall across dense nebular fields (`99.6%` on M57/NGC3132) and **`94.74%`** flux retention on compact extragalactic cores.

| v4 Held-Out RC Astro Agreement & Anti-Overfitting Proof | Official ESA Gaia DR3 Star Recall & Galaxy Core Retention |
| :---: | :---: |
| ![v4 Anti-Overfit Proof](docs/images/v4_rc_paired_and_anti_overfit_proof.png) | ![Gaia DR3 & Galaxy Core](docs/images/official_gaia_dr3_4panel_validation.png) |

### 4.3 StarX v5 (`StarXNetV2`) vs Official Open-Source StarNet Across All 6 Channels (`Ha / OIII / SII / R / G / B`)

Trained with double-verified zero-stump multi-spectral & Far-IR (`60–250 µm`) star-free backgrounds, 8-scale astronomical perceptual feature matching, and dedicated 6-channel optical priors, **`SC_Astra StarX v5` outperforms official Open-Source StarNet (`nekitmm/starnet` TF2 weights) across every narrowband and broadband channel** (`+7.88 dB` overall PSNR gain, `3.36×` lower star/halo residual):

| Channel | Wavelength & Optical Challenge | Open-Source StarNet PSNR | **SC_Astra StarX v5 PSNR** | PSNR Gain | Star / Ghost-Halo Residual (StarNet → **StarX v5**) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`Ha`** | `656.3 nm` — Steep bright PDR emission curtains ("measles") + eccentric filter ghosts | `26.33 dB` | **`35.69 dB`** | **`+9.35 dB`** | `0.0708 →` **`0.0148`** (**`4.8×` cleaner**) |
| **`OIII`** | `500.7 nm` — Strongest dielectric double-reflection filter halos | `30.47 dB` | **`36.25 dB`** | **`+5.78 dB`** | `0.0473 →` **`0.0149`** (**`3.2×` cleaner**) |
| **`SII`** | `672.4 nm` — Ultra-tight sky pedestal (zero black pockmarks) + crisp shock filaments | `29.49 dB` | **`37.13 dB`** | **`+7.65 dB`** | `0.0489 →` **`0.0187`** (**`2.6×` cleaner**) |
| **`R`** | `~640 nm` — Dense red giants + compact `HII` / extragalactic galaxy nuclei | `30.80 dB` | **`38.22 dB`** | **`+7.41 dB`** | `0.0466 →` **`0.0152`** (**`3.1×` cleaner**) |
| **`G`** | `~532 nm` — Highest Milky Way faint-star cloud density + IFN dust filaments | `28.61 dB` | **`36.93 dB`** | **`+8.31 dB`** | `0.0500 →` **`0.0147`** (**`3.4×` cleaner**) |
| **`B`** | `~450 nm` — Atmospheric dispersion bloat ($\beta \approx 1.7$) + OB Rayleigh scattering aureoles | `28.55 dB` | **`37.35 dB`** | **`+8.79 dB`** | `0.0532 →` **`0.0161`** (**`3.3×` cleaner**) |

| Unseen `8288×5644` IC 434 Horsehead `Ha`: Input vs StarX v4 vs Open-Source StarNet vs **SC_Astra StarX v5** | Dedicated 6-Channel (`Ha • OIII • SII • R • G • B`) Real-World Star Removal Showcase |
| :---: | :---: |
| ![StarX v5 vs StarNet IC434 Ha](docs/images/starx_v5_vs_starnet_ic434_ha_proof.png) | ![StarX v5 6-Channel Showcase](docs/images/starx_v5_6channel_showcase.png) |

---

## 5. Installation & Usage Guide (Windows CUDA & macOS Apple Silicon M1–M4)

### 5.1 Clone Repository & Fetch v4 Pre-Trained Weights

To keep Git clones fast and lightweight, the 6 v4 model weights (`~427 MB` total for `.pt` + `.onnx`) are hosted on **[GitHub Releases `v4.0.0`](https://github.com/Distagon-T/SC_Astra/releases/tag/v4.0.0)** with automated SHA-256 verification:

```bash
git clone https://github.com/Distagon-T/SC_Astra.git
cd SC_Astra

# Download & verify all v4 .pt and .onnx weights into models/
python download_weights.py
# Or download PyTorch .pt weights only (~213 MB) for CUDA / Apple Metal MPS:
# python download_weights.py --format pt
```

### 5.2 macOS Apple Silicon (`M1 / M2 / M3 / M4`) 1-Command Setup

After installing `/Applications/Siril.app` (1.4.x), run a single script in Terminal to auto-detect Siril's internal Python venv, install native ARM64 `torch` + `onnxruntime` + `PyQt6` + `astropy`, fetch weights, verify `Metal MPS / CoreML`, and register all plugins into Siril's `Scripts` menu:

```bash
chmod +x install_mac_m_series.sh
bash install_mac_m_series.sh
```

### 5.3 Windows (NVIDIA CUDA / DirectML / CPU) Setup

1. Install dependencies inside Siril 1.4's Python virtual environment:
   ```powershell
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" -m pip install numpy scipy astropy PyQt6 onnxruntime
   # Recommended for NVIDIA GPUs (choose cu124 or cu126 matching your driver):
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```
2. Download weights and non-destructively register SC_Astra into Siril 1.4 (automatically backs up `config.1.4.ini.bak` while preserving native Siril scripts):
   ```powershell
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" download_weights.py
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" install_to_siril.py
   ```

### 5.4 English / Chinese UI Switching & Four Ways to Run

1. **Siril 1.4 Interactive Workstation GUI (Recommended)**:
   - Open Siril 1.4 → top menu **`Scripts`** → click **`SC_Astra_Studio_EN`** (always opens in English) or **`RC_Astro_Narrowband_Suite`** / **`RC_BlurXTerminator`** / **`RC_StarXTerminator`** / **`RC_NoiseXTerminator`**.
   - **Live Language Toggle**: Non-Chinese systems automatically default to English. Click **`🌐 中文 / 🌐 EN`** at the top-right of the Studio window at any time to switch languages instantaneously (your choice is saved automatically).
   - **Recommended Linear Astrophotography Workflow**: On stacked + background-extracted linear `Ha / OIII / SII` or `L / R / G / B` masters, run **`BlurX → StarX (saves stars_*.fit) → NoiseX`**. After stretching and palette composition, recombine pinpoint stars in Siril PixelMath via `$T + stars_ha` (linear) or `~((~$T)*(~stars_sho))` (unscreen).
2. **Standalone Desktop GUI (Without Opening Siril)**:
   ```bash
   python siril_plugins/SC_Astra_Studio_EN.py --input your_master_stack.fit
   # Or pass --lang {en,zh} to any plugin script:
   python siril_plugins/RC_Astro_Narrowband_Suite.py --gui --lang en --input your_master_stack.fit
   ```
3. **Suffix-Routed Multi-File Batch Mode (GUI `▤ Batch` Tab & `--batch-dir` CLI)**:
   - Single-file mode always defaults cleanly to **`Universal Balanced (Stars=0.22, Halos=0.00, Nonstellar=0.65)`** without guessing from arbitrary single filenames.
   - Batch mode inspects **trailing channel suffixes** (`*_Ha`, `*_OIII`, `*_SII`, `*_L`, `*_R`, `*_G`, `*_B`, `*_RGB`, `*_SHO`, `*_HOO` across `.fit / .fits / .fts`, ignoring catalog prefixes like `B33` or `M31` and neutral post-tags like `_DBE` or `_stack`) to route each file to its optimal per-channel profile, falling back safely to **Universal Balanced** when unmatched:
   ```bash
   # Route an entire folder of FITS stacks by trailing filename suffix (unmatched -> Universal Balanced):
   python siril_plugins/RC_Astro_Narrowband_Suite.py --batch-dir ./masters --output-dir ./processed --by-suffix
   # Or apply uniform Universal Balanced parameters across every file in the folder:
   python siril_plugins/RC_Astro_Narrowband_Suite.py --batch-dir ./masters --output-dir ./processed --uniform
   ```
4. **Automated Siril `.ssf` Scripts & Single-File Headless CLI**:
   ```siril
   requires 1.4.0
   load Ha_stacked.fit
   pyscript "/path/to/SC_Astra/siril_plugins/RC_BlurXTerminator.py" --apply --sharpen-stars 0.30 --sharpen-nonstellar 0.75
   pyscript "/path/to/SC_Astra/siril_plugins/RC_StarXTerminator.py" --apply --generate-stars
   pyscript "/path/to/SC_Astra/siril_plugins/RC_NoiseXTerminator.py" --apply --denoise 0.90 --detail 0.15
   save Ha_starless_clean.fit
   ```
   ```bash
   python siril_plugins/RC_Astro_Narrowband_Suite.py --input Ha_raw.fit --output Ha_clean_starless.fit --stars-output Ha_stars.fit --preset ha
   ```

---

## 6. Fine-Tuning & Reproducing Training on Your Own FITS Stacks

To fine-tune the local networks further on your own cooled-CMOS `.fit / .fits` stacks while keeping all 6 anti-overfitting safeguards active:

1. Place high-SNR master stacks into `datasets/community_amateur_fits/masters/` (and optional paired reference frames into `datasets/rc_astro_paired_fits/`).
2. Build the target-disjoint tile bank and run regularized v4 training + `WiSE-FT` Pareto selection:
   ```bash
   python training/build_v4_community_rc_bank.py
   python training/train_v4_regularized.py --model all --steps 2000 --batch-size 16 --crop-size 160
   python tests/v4_overfit_and_rc_paired_benchmark.py
   ```
3. Run the full automated unit & cross-platform UI test suite:
   ```bash
   python tests/test_core_engine.py
   python tests/test_mac_mps_and_studio_ui.py
   ```
Updated `.pt` and `.onnx` weights in `models/` are hot-reloaded automatically by mtime cache—no Siril restart required.

---

## License & Acknowledgments

Released under the **[GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE)**. Built upon open astronomical software, catalogs, and research from the Siril Team (`sirilpy`), Astropy, NASA MAST (HST/JWST), ESA Gaia DR3, NAFNet (Chen et al., ECCV 2022), WiSE-FT (Wortsman et al., CVPR 2022), and the amateur astrophotography community. `SC_Astra` is an independent open-source project and is not affiliated with or endorsed by RC Astro; all neural weights were trained independently from scratch on local GPU hardware.
