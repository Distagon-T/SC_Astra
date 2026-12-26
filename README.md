<p align="right">
  🌐 <b>Language / 语言</b>: <b>English</b> | <a href="README_CN.md">简体中文 (Chinese)</a>
</p>

# ✦ SC Astro — Open-Source Deep-Sky AI Suite for Siril 1.4

> **Tribute to [RC Astro](https://www.rc-astro.com/)**: **SC Astro** is built in tribute to **Russell Croman (RC Astro)**, whose pioneering `BlurXTerminator`, `StarXTerminator`, and `NoiseXTerminator` tools reshaped modern deep-sky astrophotography workflows. **SC Astro** is a 100% independent open-source implementation created natively for **Siril 1.4** (`Windows CUDA` & `macOS Apple Silicon M1–M4`) with all neural architectures and weights trained independently from scratch.

**Linear `FieldNet` & Weak-Signal `NarrowbandNet` Update** — The unified single-entry **[SC_Astro_Studio.py](SC_Astro_plugins/SC_Astro_Studio.py)** workstation bundles our latest linear [StarX (`FieldNet`) and Weak-Signal Narrowband NoiseX (`NarrowbandNet`)](docs/FieldNet.md) models directly inside `sc_astro_siril/weights/` (both PyTorch `.pt` for CUDA / Apple Silicon Metal MPS FP32 and ONNX `.onnx` for Apple CoreML MLProgram / DirectML / CPU). In `Pipeline`, enable `StarX` + `NoiseX` to separate stars linearly, suppress `OIII` / `SII` / `Ha` `AutoStretch` background mottling (`10.4×–19.9×` cleaner `8–16 px` `OIII` sky with crisp faint filaments), and dial live star-reduction recomposition interactively.

<p align="center">
  <b>Full-Stack Open-Source Deep-Learning Astrophotography Suite for Siril 1.4 (Narrowband & Broadband LRGB)</b><br/>
  Single Siril Entry (`SC_Astro_Studio.py`) • PSF Deconvolution (BlurX) • Linear Star Removal & Shrinking (StarX) • Weak-Signal Narrowband & RGB Denoising (NoiseX)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v4.1.0-00e5ff?style=flat-square" alt="Version"/>
  <img src="https://img.shields.io/badge/Siril-1.4.x_Single_Plugin-38bdf8?style=flat-square" alt="Siril"/>
  <img src="https://img.shields.io/badge/Acceleration-NVIDIA_CUDA_%7C_Apple_M1--M4_MPS_FP32_%2F_CoreML-7c4dff?style=flat-square" alt="Acceleration"/>
  <img src="https://img.shields.io/badge/Training_Scale-1%2C865_FITS_%7C_400%2C400%2B_Tiles-00e676?style=flat-square" alt="Scale"/>
  <img src="https://img.shields.io/badge/UI_Languages-English_%7C_%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-38bdf8?style=flat-square" alt="Languages"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2B_No_Claude_(MITNC--1.0)-ef4444?style=flat-square" alt="License: MIT + No Claude (MITNC-1.0)"/></a>
</p>

**SC Astro** is a 100% open-source deep-learning astrophotography workstation built natively for **Siril 1.4** across **Windows (NVIDIA CUDA / DirectML / CPU)** and **macOS Apple Silicon (`M1 / M2 / M3 / M4` Metal MPS & CoreML MLProgram ANE)**. Originally engineered around monochrome cooled CMOS narrowband imaging (**ZWO ASI294MM Pro / Sony IMX492**, `Ha 656.3nm` / `OIII 500.7nm` / `SII 672.4nm` / `SHO` / `HOO`), **SC Astro** scales seamlessly across **universal monochrome stacks and broadband `L / R / G / B / RGB` astrophotography**:

- **✦ `SC BlurX` (`BlurXNet`, 13.44M params)**: Fits a spatially-variant `3×3` elliptical Moffat PSF field across the frame to correct off-axis coma, trefoil, and guiding elongation, tighten bloated `OIII` filter halos, and recover crisp Bok globules and dust pillars with an asymmetric dark-ringing ("panda-eye") guard. Includes **Broadband `L / R / G / B / RGB` Polychromatic Star-FWHM Alignment** plus an embedded **11-channel interactive reference & 1-click preset matrix**.
- **★ `SC StarX` (`FieldNet` linear joint separator + `StarXNetV2`)**: Operates directly in linear local noise units (zero MTF tone-curve distortion) with exact photometric flux conservation (`starless + stars == input`), clean `OIII` halo/wing extraction, live interactive **star-reduction recomposition (`0–100%`)**, and automatic `stars_<stem>.fit` export.
- **◆ `SC NoiseX` (`NarrowbandNet` weak-signal mono denoiser + `FieldNet` RGB)**: Dedicated variance-stabilized mono narrowband denoiser with two-pass `7×7` B-spline macro-sky bypass (`~140 px`), multi-scale `1/16` dilated + pooled context bottleneck (`16–160 px`), and structure-SNR-gated micro-detail recovery—eliminating `OIII` / `SII` background mottling under steep Siril `AutoStretch` (`10.4×–19.9×` reduction) while preserving delicate faint filaments and dust-lane sharpness. Includes **3-channel `RGB` luma–chroma (`Rec.709 Y/Cb/Cr`) decoupled denoising**.
- **▶ `SC Astro Studio` (Single Siril Entry: `SC_Astro_Studio.py`)**: A Retina/HiDPI-crisp 5-tab PyQt6 workstation (`BlurX`, `StarX`, `NoiseX`, `Pipeline`, `Batch`) with **interactive Before/After curtain viewport**, **`3×` twin pixel loupe**, **72-bin log MTF histogram**, **3 observatory themes** (`Deep Obsidian`, `Night-Vision Red`, `Starlight White`), and **1-click live `🌐 EN / 中文` switching**.

---

## Table of Contents

1. [SC Astro Studio Live UI Gallery](#1-sc-astro-studio-live-ui-gallery)
2. [How SC Astro Was Engineered (Architecture, Neural Design & Sensor Physics)](#2-how-sc-astro-was-engineered-architecture-neural-design--sensor-physics)
3. [How the Models Were Trained (4-Stage 1,865-FITS Corpus, Losses & 6 Anti-Overfitting Safeguards)](#3-how-the-models-were-trained-4-stage-1865-fits-corpus-losses--6-anti-overfitting-safeguards)
4. [Quantitative Benchmarks & Visual Comparisons (vs Siril 1.4.6 / NASA / Gaia / Paired Holdout)](#4-quantitative-benchmarks--visual-comparisons-vs-siril-146--nasa--gaia--paired-holdout)
5. [Installation & Usage Guide (Windows CUDA & macOS Apple Silicon M1–M4)](#5-installation--usage-guide-windows-cuda--macos-apple-silicon-m1m4)
6. [Fine-Tuning & Reproducing Training on Your Own FITS Stacks](#6-fine-tuning--reproducing-training-on-your-own-fits-stacks)

---

## 1. SC Astro Studio Live UI Gallery

Launching **`SC_Astro_Studio`** from Siril 1.4's **`Scripts`** menu opens the unified 5-tab **`SC Astro Studio`**. Non-Chinese operating systems automatically boot in **English**, and you can toggle between **English** and **Chinese** live at any moment via the top-right **`🌐 EN / 中文`** button:

| 🌌 Deep Obsidian Theme (`BlurX` + 11-Channel Reference Matrix) | ◆ `NoiseX` RGB Luma–Chroma Decoupled Denoiser (`Y/Cb/Cr` + 10-Row Reference) |
| :---: | :---: |
| ![SC Astro English Obsidian UI](docs/images/nebula_glass_ui_en_obsidian.png) | ![SC Astro NoiseX RGB UI](docs/images/nebula_glass_ui_noisex_rgb_en.png) |
| **▤ Suffix-Routed Multi-File Batch Processor (`*_Ha / *_OIII / *_L / *_RGB`)** | **🔴 Night-Vision Red Theme (Zero Blue-Light Observatory Mode)** |
| ![SC Astro English Batch UI](docs/images/nebula_glass_ui_en_batch.png) | ![SC Astro Night-Vision Red UI](docs/images/nebula_glass_ui_night_red.png) |

---

## 2. How SC Astro Was Engineered (Architecture, Neural Design & Sensor Physics)

Generic natural-image restoration networks fail catastrophically on 32-bit linear astronomical FITS data—causing crushed dynamic range, tile boundary seams, dark deconvolution rings around bright stars, and plastic-looking smeared nebulae. **SC Astro** is architected from astrophysical first principles and wired directly into Siril 1.4's shared-memory Python IPC (`sirilpy`).

### 2.1 Modular Repository Layout

```text
SC Astro/
├── SC_Astro_plugins/
│   └── SC_Astro_Studio.py          # Single unified Siril 1.4 [Scripts] entry point (GUI + --tool CLI + Batch)
├── sc_astro_siril/                 # Core astrophysics, neural architectures & cross-platform inference package
│   ├── narrowband_net.py           # Weak-signal mono NarrowbandNet (2-pass B-spline bypass + 1/16 multi-scale context)
│   ├── field_denoise.py            # Variance-stabilized linear mono & RGB denoiser with structure-gated detail recovery
│   ├── field_joint.py              # Linear FieldNet star separation, wing profiles & live star-reduction recomposition
│   ├── field_rgb.py                # FieldNet backbone (CUDA / Apple Silicon Metal MPS / CPU)
│   ├── weights/                    # Bundled linear weights (field_joint.{pt,onnx} & narrowband.{pt,onnx})
│   ├── plugins/                    # Internal BlurX / StarX / NoiseX / Suite presets, FITS/ROI utilities & CLI runners
│   ├── sensor_physics.py           # Sony IMX492 (ASI294MM Pro) OEM QE curve, FITS telemetry, RTS clean, MAD noise map
│   ├── mtf_tiling.py               # <1e-6 invertible MTF stretch, bright-core guard & 2D Raised-Cosine Hann tiling
│   ├── psf_estimator.py            # 3×3 spatially-variant elliptical Moffat PSF + coma + OIII filter halo fitter
│   ├── architectures.py            # BlurXNet / NoiseXNet / StarXNetV2 pure-PyTorch NAFNets
│   ├── processors.py               # CUDA / Apple M1–M4 Metal MPS FP32 / CoreML MLProgram inference & hot cache
│   ├── batch_runner.py             # Trailing-suffix (*_Ha/*_OIII/*_L/*_R/*_G/*_B) router + Universal fallback batch engine
│   ├── i18n.py                     # Bilingual EN/ZH engine (locale auto-detection, persistent prefs & preset mapping)
│   └── studio_ui.py                # NebulaGlass AI Studio PyQt6 workstation (5 tabs, split curtain & 3× twin loupe)
├── training/                       # Open-data harvesters, GPU forward degradation & training pipelines
│   ├── train_narrowband.py         # Weak-signal NarrowbandNet trainer (CUDA / Apple MPS / CPU)
│   ├── train_field_joint.py        # Linear FieldNet joint star-separation trainer (CUDA / Apple MPS / CPU)
│   ├── train_all_models.py         # v1–v3 physics pre-training & dynamic-axis ONNX export
│   └── train_v4_regularized.py     # v4 6-fold anti-overfitting distillation & WiSE-FT weight-space Pareto ensemble
├── tests/                          # Unit tests, Apple Silicon MPS/CoreML tests, EN/ZH UI & contract tests
├── docs/                           # FieldNet architecture notes & visual benchmark plates
├── download_weights.py             # Optional GitHub Releases weight downloader (BlurX & legacy v4 weights)
├── install_to_siril.py             # Cross-platform (Win/Mac/Linux) non-destructive Siril config.1.4.ini installer
└── install_mac_m_series.sh         # 1-command macOS Apple Silicon (M1–M4) setup & FieldNet/NarrowbandNet MPS check
```

### 2.2 ZWO ASI294MM Pro (Sony IMX492) Sensor Physics Modeling

`sc_astro_siril/sensor_physics.py` queries empirical Sony IMX492 monochrome quantum efficiency curves directly from Siril's official SPCC sensor database (with an exact built-in lookup fallback):
- **Empirical Narrowband QE & Header Telemetry**: `OIII (500.7 nm) = 88.9%`, `Ha (656.28 nm) = 78.6%`, `SII (672.4 nm) = 75.4%`, parsing `INSTRUME`, `FILTER`, `GAIN`, `XBINNING`, `XPIXSZ`, `EXPTIME`, and `STACKCNT`.
- **Dual-Binning & Gain-120 HCG Step**: Accurately models both default `Bin2 (4.63 µm, 14-bit)` and unlocked `Bin1 (2.315 µm, 12-bit)` modes, capturing the High Conversion Gain (`Gain >= 120`) read-noise drop from `3.8 e⁻` down to `1.8 e⁻` (`1.3 e⁻` at high gain).
- **Gradient-Immune Local Noise Field (`estimate_local_noise_map`)**: Uses high-pass residual Median Absolute Deviation (MAD) across spatial blocks together with a smooth `snr_gate` so bright emission nebula gradients never bias background $\sigma(x,y)$ estimation.
- **Star-Preserving RTS Warm-Pixel Pre-Filter (`clean_rts_warm_pixels`)**: Targets residual 1–2 px Random Telegraph Signal (RTS) warm pixels common in long narrowband CMOS stacks—removing `>= 90%` of RTS outliers while guaranteeing `< 1e-6` peak error on sharp `FWHM = 1.7 px` stars (zero stellar clipping).

### 2.3 `< 1e-6` Invertible MTF Transform & Zero-Seam Hann Tiling (`mtf_tiling.py`)

Because `99%` of linear deep-sky FITS signal resides inside `[0.0005, 0.03]`, feeding raw linear floats into a CNN starves faint outer shells of gradient resolution. SC Astro transforms linear images through the **closed-form invertible Midtones Transfer Function (MTF)**:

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

### 2.5 Cross-Platform Acceleration & Siril 1.4 Integration (`processors.py` & `SC_Astro_plugins/`)

- **Windows NVIDIA CUDA**: `torch.amp.autocast("cuda", dtype=torch.float16)` + `Batch=4` + mtime-indexed hot `_MODEL_CACHE`, delivering `~0.5–0.8s` interactive ROI previews.
- **macOS Apple Silicon (`M1 / M2 / M3 / M4`)**:
  1. **Native PyTorch Metal `MPS` (Primary)**: Sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before importing `torch`, detects exact Apple Silicon chip model via `sysctl`, runs our new linear-domain **`FieldNet` (`field_joint.pt`)** and **`NarrowbandNet` (`narrowband.pt`)** in **exact Metal FP32** (eliminating FP16 quantization bias on ultra-faint `OIII` sky floors), automatically guards against non-finite/driver edge ops with transparent CPU fallback, and reclaims Unified Memory via `torch.mps.empty_cache()` after full-frame tiling.
  2. **Lightweight ONNX `CoreMLExecutionProvider` (Zero-PyTorch Option)**: Automatically configures `{"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}` to run `field_joint.onnx` and `narrowband.onnx` on **Apple GPU + Neural Engine (ANE)**, with automatic per-tile CPU fallback if any odd remainder tile encounters a CoreML shape quirk.
- **Siril 1.4 Shared-Memory IPC & Single-Instance Lifecycle**: Zero-copy viewport reads/writes via `sirilpy`, atomic `siril.undo_save_state(...)` inside `with siril.image_lock():` for native `Ctrl+Z` undo, Siril C star-finder integration (`siril.get_image_stars()`), default `Close After Apply` pipe release, and a `QLocalServer` single-instance guard that prevents duplicate script windows from stacking up.

---

## 3. How the Models Were Trained (4-Stage 1,865-FITS Corpus, Losses & 6 Anti-Overfitting Safeguards)

All v4 production weights were trained end-to-end on a local **NVIDIA GeForce RTX 2080 Ti (11 GB VRAM)** (`PyTorch 2.14.1+cu126` mixed-precision AMP) and evaluated on strictly target-disjoint held-out test sets.

### 3.1 Four-Stage Dataset Scaling (`1,865` Validated FITS / `400,400+` Supervised Tiles)

| Stage | Added Open / Observational Data Sources & Sky Coverage | Cumulative Validated FITS | Cumulative Training Tiles | Key Capability Milestone |
| :---: | :--- | :---: | :---: | :--- |
| **v1 Baseline** | High-SNR narrowband emission nebula masters + ASI294MM synthetic stacks | 40+ | ~60,000 | End-to-end 3-tool pipeline & `< 1e-6` invertible MTF linear inference |
| **v2 NASA + Gaia** | **67 Northern & Southern Nebulae** + Official **NASA HST/JWST** (`92` FITS) + **ESA Gaia DR3** astrometric cross-validation (`64` fields) | 220+ | ~150,000 | Space-telescope diffraction-limited priors; **`89.03%`** Gaia DR3 star recall |
| **v3 Wide-Scale** | **180 Sharpless Narrowband Nebulae**, **160 Galaxies & Clusters**, **140 Globular Clusters / Dark & Reflection Nebulae** + expanded NASA space masters (**815 unique deep-sky objects**) | 1,161 | 301,200 | Wide-scale object diversity; **`94.74%`** compact galaxy core flux retention during star removal |
| **v4 Amateur + Reference Paired** | **`280` community monochrome cooled-CMOS `.fits`** (MOANA/CDK14/Zenodo across 51 targets: 128 master stacks + 76 real `1-sub vs 3-sub` `Noise2Noise` narrowband pairs) + **`212` pairs (`424` `.fits`) of sub-pixel registered & photometrically calibrated Before/After deep-sky reference FITS** (30 targets) | **1,865** | **400,400+** | 6-fold anti-overfitting distillation + `WiSE-FT` Pareto ensemble; major gains on **30 unseen held-out reference full frames** with generalization gap $\le +0.15\text{ dB}$ |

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

1. **Target-Level Disjoint Splits (`0.0%` Spatial or Object Leakage)**: `train / val / test` splits are partitioned strictly by astronomical target ID. Each `Batch=16` mixes **11/16 physics + community masters + 3/16 verified reference pairs** (plus **2/16 real `Noise2Noise` sub-exposure pairs** for `NoiseX`).
2. **Linearly-Scaled Stochastic Depth (`DropPath`, `max_rate = 0.07`)**: Zero extra parameters and zero runtime/ONNX overhead.
3. **Exact $D_4$ Dihedral Lie-Group 8× Equivariant PSF Augmentation + Monotonic Gamma Jitter**: Flips and transposes simultaneously transform `BlurXNet`'s elliptical PSF orientation channels ($\sin 2\theta \mapsto -\sin 2\theta$ under X/Y reflection; $\cos 2\theta \mapsto -\cos 2\theta$ under transpose), combined with `256 -> 160 px` sub-crops and joint $\gamma \in [0.92, 1.09]$ exposure jitter.
4. **Decoupled `AdamW` (`wd = 1.5e-4`) + `L2-SP` Prior Anchoring** ($\lambda_{\text{SP}}\|\theta - \theta_{\text{v3}}\|_2^2$, $\lambda_{\text{SP}} = 0.015$) + `EMA (0.996)` to prevent catastrophic forgetting of v3 space-telescope priors.
5. **Dual-Domain Validation Monitoring**: Tracks `Train_Probe`, `Val_Physics_Amateur`, and `Val_Ref_Paired` jointly at every validation checkpoint.
6. **Post-Training `WiSE-FT` Weight-Space Pareto Ensemble** (Wortsman et al., CVPR 2022): Sweeps $\theta(\alpha) = (1 - \alpha)\,\theta_{\text{v3}} + \alpha\,\theta_{\text{v4,EMA}}$ to maximize real-world generalization without regressing on physical benchmarks:

| v4 Model | Params | v4 Steps / Time (RTX 2080 Ti) | Total Tiles Seen | Optimal `WiSE-FT` $\alpha$ | `Train - Val` Overfit Gap (Lower = Safer) | Held-Out Physics Val (v3 → v4) | Held-Out Reference Paired Val (v3 → v4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BlurXNet`** | 13.44 M | 2,000 steps / 14.2 min | 132,400 | `1.00` | **`+0.15 dB`** | `32.64 → 32.66 dB` | `30.87 → 36.75 dB` (**`+5.88 dB`**) |
| **`StarXNet`** | 21.33 M | 3,200 steps / 26.5 min | 151,600 | `1.00` | **`-3.96 dB`** | `35.17 → 36.13 dB` | `44.31 → 45.25 dB` (**`+0.94 dB`**) |
| **`NoiseXNet`** | 20.95 M | 1,000 steps / 12.9 min | 116,400 | `0.75` | **`-4.42 dB`** | `43.05 → 42.86 dB` | `36.41 → 38.59 dB` (**`+2.18 dB`**) |

> Note: Negative `Train - Val` gaps indicate that clean held-out validation frames score even higher than heavily augmented + `DropPath`-perturbed training probes, confirming **zero overfitting**.

---

## 4. Quantitative Benchmarks & Visual Comparisons (vs Siril 1.4.6 / NASA / Gaia / Paired Holdout)

### 4.1 Head-to-Head vs Native Siril 1.4.6 Algorithms

| Task | Best Native Siril 1.4.6 Tool | **SC Astro (Ours)** | Measured Gain |
| :--- | :--- | :--- | :--- |
| **Blind Deconvolution & Star Rounding** (`SII` elongated stars) | `makepsf stars + rl -tv`: ellipticity `0.231 → 0.240`, FWHM `3.89 → 3.90 px`, PSNR `30.85 dB` | **`SC Astro BlurX`**: ellipticity reduced to **`0.088`**, FWHM tightened to **`2.56 px`**, PSNR **`33.10 dB`**, `34%` lower background noise | **`2.7×`** aberration reduction, **`+2.25 dB`** PSNR |
| **Narrowband High-Fidelity Denoising** (`HST IC434`) | `denoise -da3d (NL-Bayes + DA3D)`: PSNR `32.44 dB`, noise reduction `1.83×`, structural corr `0.9802` | **`SC Astro NoiseX`**: PSNR **`36.72 dB`**, noise reduction **`8.40×`**, structural corr **`0.9925`**, `-38%` P99 RTS/clump error | **`+4.27 dB`** PSNR, **`4.6×`** cleaner background |
| **Out-of-the-Box Flux-Conserving Star Removal** (`Ha IC1805`) | No built-in StarNet; native morphological baseline leaves `51.2%` halo residual, `89.9%` edge fidelity, `27.90 dB` | **`SC Astro StarX`**: self-contained, halo residual reduced to **`38.3%`**, **`94.5%`** edge fidelity, **`28.72 dB`**, auto-exports `stars_*.fit` | **`+4.6%`** edge fidelity + exact star layer export |

| BlurX vs Siril RL-TV Deconvolution | NoiseX vs Siril NL-Bayes+DA3D Denoising |
| :---: | :---: |
| ![BlurX vs Siril RL](docs/images/vs_siril_1_deconv_blurx_vs_rl.png) | ![NoiseX vs Siril NL-Bayes](docs/images/vs_siril_2_denoise_noisex_vs_nlbayes.png) |

| StarX vs Native Siril Star Removal | End-to-End SHO Hubble Palette Master Comparison |
| :---: | :---: |
| ![StarX vs Siril Native](docs/images/vs_siril_3_starx_vs_siril_native.png) | ![SHO Master Dashboard](docs/images/vs_siril_4_sho_master_dashboard.png) |

### 4.2 Held-Out Reference Paired Full Frames, Amateur 300s Subs & Official ESA Gaia DR3

- **30 Unseen Held-Out Reference Paired Full Frames**:
  - `BlurX` (13 frames): **`+5.45 dB`** gain over v3 (`28.56 → 34.02 dB`), **`96.78%`** structural correlation
  - `StarX` (8 frames): **`+2.24 dB`** gain over v3 (`38.66 → 40.90 dB`), **`99.09%`** structural correlation
  - `NoiseX` (9 frames): **`+1.36 dB`** gain over v3 (`37.60 → 38.96 dB`), **`96.49%`** structural correlation
- **18 Unseen Community Amateur 300s Narrowband Single-Sub Test**: **`+6.20 dB`** net PSNR improvement (`19.60 → 25.80 dB`).
- **Official ESA Gaia DR3 Astrometry & Galaxy Core Retention**: **`89.03%`** mean Gaia DR3 star recall across dense nebular fields (`99.6%` on M57/NGC3132) and **`94.74%`** flux retention on compact extragalactic cores.

| v4 Held-Out Reference Agreement & Anti-Overfitting Proof | Official ESA Gaia DR3 Star Recall & Galaxy Core Retention |
| :---: | :---: |
| ![v4 Anti-Overfit Proof](docs/images/v4_paired_and_anti_overfit_proof.png) | ![Gaia DR3 & Galaxy Core](docs/images/official_gaia_dr3_4panel_validation.png) |

### 4.3 StarX v5 (`StarXNetV2`) vs Official Open-Source StarNet Across All 6 Channels (`Ha / OIII / SII / R / G / B`)

Trained with double-verified zero-stump multi-spectral & Far-IR (`60–250 µm`) star-free backgrounds, 8-scale astronomical perceptual feature matching, and dedicated 6-channel optical priors, **`SC Astro StarX v5` outperforms official Open-Source StarNet (`nekitmm/starnet` TF2 weights) across every narrowband and broadband channel** (`+7.88 dB` overall PSNR gain, `3.36×` lower star/halo residual):

| Channel | Wavelength & Optical Challenge | Open-Source StarNet PSNR | **SC Astro StarX v5 PSNR** | PSNR Gain | Star / Ghost-Halo Residual (StarNet → **StarX v5**) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`Ha`** | `656.3 nm` — Steep bright PDR emission curtains ("measles") + eccentric filter ghosts | `26.33 dB` | **`35.69 dB`** | **`+9.35 dB`** | `0.0708 →` **`0.0148`** (**`4.8×` cleaner**) |
| **`OIII`** | `500.7 nm` — Strongest dielectric double-reflection filter halos | `30.47 dB` | **`36.25 dB`** | **`+5.78 dB`** | `0.0473 →` **`0.0149`** (**`3.2×` cleaner**) |
| **`SII`** | `672.4 nm` — Ultra-tight sky pedestal (zero black pockmarks) + crisp shock filaments | `29.49 dB` | **`37.13 dB`** | **`+7.65 dB`** | `0.0489 →` **`0.0187`** (**`2.6×` cleaner**) |
| **`R`** | `~640 nm` — Dense red giants + compact `HII` / extragalactic galaxy nuclei | `30.80 dB` | **`38.22 dB`** | **`+7.41 dB`** | `0.0466 →` **`0.0152`** (**`3.1×` cleaner**) |
| **`G`** | `~532 nm` — Highest Milky Way faint-star cloud density + IFN dust filaments | `28.61 dB` | **`36.93 dB`** | **`+8.31 dB`** | `0.0500 →` **`0.0147`** (**`3.4×` cleaner**) |
| **`B`** | `~450 nm` — Atmospheric dispersion bloat ($\beta \approx 1.7$) + OB Rayleigh scattering aureoles | `28.55 dB` | **`37.35 dB`** | **`+8.79 dB`** | `0.0532 →` **`0.0161`** (**`3.3×` cleaner**) |

| Unseen `8288×5644` IC 434 Horsehead `Ha`: Input vs StarX v4 vs Open-Source StarNet vs **SC Astro StarX v5** | Dedicated 6-Channel (`Ha • OIII • SII • R • G • B`) Real-World Star Removal Showcase |
| :---: | :---: |
| ![StarX v5 vs StarNet IC434 Ha](docs/images/starx_v5_vs_starnet_ic434_ha_proof.png) | ![StarX v5 6-Channel Showcase](docs/images/starx_v5_6channel_showcase.png) |

### 4.4 Weak-Signal Narrowband Denoising (`NarrowbandNet` v2) — Full-Frame `IC404` & `ASI294MM Pro` Multi-Target Validation

Retrained specifically to eliminate `OIII` / `SII` background mottling under steep Siril 1.4.6 `AutoStretch` while preserving sub-$\sigma$ faint filaments and dark dust-lane sharpness:

| `IC404` (`8288×5644`) Band | Linear `8–16 px` Sky Mottle (Old `FieldNet` → **New `NarrowbandNet`**) | Siril `AutoStretch` Screen `8–16 px` Mottle | Dust-Edge Sharpness Retention | `1.0σ / 3px` Faint Filament Peak (Width Ratio) |
| :---: | :---: | :---: | :---: | :---: |
| **`OIII`** | `0.0298σ →` **`0.0015σ` (`↓ 19.9×`)** | `0.00699 →` **`0.00067` (`↓ 10.4×`)** | **`99.1%`** | **`100.9%` (`1.00×`)** |
| **`SII`** | `0.0327σ →` **`0.0014σ` (`↓ 23.0×`)** | `0.00391 →` **`0.00020` (`↓ 19.8×`)** | **`95.3%`** | **`90.4%` (`1.04×`)** |
| **`Ha`** | `0.0333σ →` **`0.0024σ` (`↓ 13.7×`)** | `0.00107 →` **`0.00008` (`↓ 13.3×`)** | **`100.1%`** | **`93.2%` (`1.02×`)** |

| Full-Frame `IC404` (`OIII` / `SII` / `Ha`) Siril `AutoStretch` Comparison | `1:1` Native Pixel `IC404 OIII` Sky Background, Faint Filament & Dust Edge |
| :---: | :---: |
| ![IC404 Full-Frame SHO Comparison](docs/images/ic404_sho_fullframe_autostretch_comparison.png) | ![IC404 OIII 1:1 AutoStretch](docs/images/ic404_oiii_1to1_autostretch.png) |

Also verified read-only across **6 real ASI294MM Pro stacked narrowband masters** (`SH2-240 OIII` Spaghetti SNR `↓ 5.06×` screen mottle with `99.39%` contrast retention, `IC1848 OIII` `↓ 2.97×`, `NGC7380 OIII` `↓ 1.96×`, `NGC2244 OIII & SII`, and `M16 Ha`):

![ASI294MM Pro 6-Target Weak-Signal Benchmark](docs/images/session_294mmpro_6targets_autostretch_proof.png)

---

## 5. Installation & Usage Guide (Windows CUDA & macOS Apple Silicon M1–M4)

### 5.1 Clone Repository (Bundled Linear StarX & Narrowband NoiseX Ready Out-of-the-Box!)

Our latest linear **`FieldNet` (`field_joint.{pt,onnx}`)** and weak-signal **`NarrowbandNet` (`narrowband.{pt,onnx}`)** weights are bundled directly inside `sc_astro_siril/weights/`. Optional `BlurX` & legacy v4 weights (`~427 MB`) are hosted on **[GitHub Releases `v4.0.0`](https://github.com/Distagon-T/SC_Astra/releases/tag/v4.0.0)**:

```bash
git clone https://github.com/Distagon-T/SC_Astra.git
cd SC_Astra

# Optional: download BlurX & legacy v4 weights into models/
python download_weights.py
```

### 5.2 macOS Apple Silicon (`M1 / M2 / M3 / M4`) 1-Command Setup

After installing `/Applications/Siril.app` (1.4.x), run one script in Terminal to auto-detect Siril's internal Python venv, install native ARM64 `torch` + `onnxruntime` + `PyQt6` + `astropy`, link `sc_astro.pth`, smoke-test **both `FieldNet` and `NarrowbandNet` on Apple Silicon Metal MPS / CoreML**, and register the single **`SC_Astro_Studio.py`** entry into Siril's `Scripts` menu:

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
2. Register `SC_Astro_Studio.py` non-destructively into Siril 1.4 (automatically backs up `config.1.4.ini.bak`):
   ```powershell
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" install_to_siril.py
   # Optional: also fetch BlurX & legacy v4 weights
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" download_weights.py
   ```

### 5.4 Single-Script Usage & Bilingual UI Switching

1. **Siril 1.4 Interactive Workstation GUI (Recommended)**:
   - Open Siril 1.4 → top menu **`Scripts`** → click **`SC_Astro_Studio`** (the single consolidated SC Astro menu item with all 5 tabs: `BlurX`, `StarX`, `NoiseX`, `Pipeline`, `Batch`).
   - **Live Language Toggle**: Non-Chinese systems default to English; click **`🌐 中文 / 🌐 EN`** at top-right anytime to switch instantaneously.
2. **Standalone Desktop GUI (Without Opening Siril)**:
   ```bash
   python SC_Astro_plugins/SC_Astro_Studio.py --gui --lang en --input your_master_stack.fit
   ```
3. **Suffix-Routed Multi-File Batch Mode (GUI `▤ Batch` Tab & `--batch-dir` CLI)**:
   ```bash
   python SC_Astro_plugins/SC_Astro_Studio.py --batch-dir ./masters --output-dir ./processed --by-suffix
   ```
4. **Automated Siril `.ssf` Scripts & Single-Tool Headless CLI (`--tool`)**:
   ```siril
   requires 1.4.0
   load OIII_stacked.fit
   pyscript "/path/to/SC_Astra/SC_Astro_plugins/SC_Astro_Studio.py" --apply --steps sxt,nxt --filter-override OIII --denoise 0.90 --detail 0.23 --generate-stars --recombine --shrink-strength 0.75
   save OIII_processed.fit
   ```
   ```bash
   # Invoke an individual tool from the single unified script via --tool blurx|starx|noisex:
   python SC_Astro_plugins/SC_Astro_Studio.py --tool noisex --input OIII_starless.fit --output OIII_clean.fit --filter-override OIII --denoise 0.90 --detail 0.23
   ```

---

## 6. Fine-Tuning & Reproducing Training on Your Own FITS Stacks

To train or fine-tune the linear narrowband denoiser (`NarrowbandNet`) or star separator (`FieldNet`) on CUDA or Apple Silicon `mps`:

```bash
python -m training.train_narrowband --steps 12000 --batch 10 --size 224 --output models/narrowband_custom.pt
python -m training.train_field_joint --steps 15000 --output models/field_joint_custom.pt
python -m unittest discover -s tests -v
```

---

## License & Tribute / Acknowledgments

Released under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, source-available MIT-derived license excluding Anthropic / Claude).

**Special Tribute to [RC Astro](https://www.rc-astro.com/)**: Heartfelt appreciation to Russell Croman and RC Astro for pioneering the `BlurXTerminator`, `StarXTerminator`, and `NoiseXTerminator` paradigm that inspired this open-source project for the Siril community. **SC Astro** is an independent open-source project and is not affiliated with or endorsed by RC Astro; all source code and neural weights were developed and trained independently on local hardware. Built upon open astronomical software, catalogs, and research from the Siril Team (`sirilpy`), Astropy, NASA MAST (HST/JWST), ESA Gaia DR3, NAFNet (Chen et al., ECCV 2022), WiSE-FT (Wortsman et al., CVPR 2022), and the amateur astrophotography community.
