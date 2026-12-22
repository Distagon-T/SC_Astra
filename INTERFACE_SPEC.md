# RC Astro Narrowband Suite for Siril 1.4.6 — Interface & Architecture Specification

## Environment Rules (CRITICAL)
1. **Disk Constraint**: `C:` has limited space (~11 GB). **NEVER** write datasets, caches, temp files, or virtual environments to `C:`. Always set `TEMP=E:\myAstraAddon\.tmp`, `TMP=E:\myAstraAddon\.tmp`, `ASTROP_CACHE` / `ASTROPY_CACHEDIR=E:\myAstraAddon\.tmp\astropy` when running scripts.
2. **Python Executable**: Always use Siril 1.4.6's Python 3.12 interpreter:
   `C:\Users\Administrator\AppData\Local\siril\venv\Scripts\python.exe`
   It already has `E:\myAstraAddon\.py312_packages` and `E:\myAstraAddon` in `sys.path` via `my_astra_addon.pth`.

---

## 1. Core Package: `rc_astro_siril` (`E:\myAstraAddon\rc_astro_siril\`)

### 1.1 `rc_astro_siril/sensor_physics.py`
Models **ZWO ASI294MM Pro (Sony IMX492 monochrome cooled CMOS)** and narrowband (`Ha 656.28nm`, `OIII 500.7nm`, `SII 672.4nm`) physics:
- Loads OEM Sony IMX492 QE curve from `C:\Users\Administrator\AppData\Local\siril-spcc-database\mono_sensors\Sony_IMX492.json` with built-in fallback lookup (`QE(OIII=500.7nm)=0.889`, `QE(Ha=656.28nm)=0.785`, `QE(SII=672.4nm)=0.754`).
- `FILTER_CODES: dict[str, float] = {"Broadband": 0.0, "Ha": 0.25, "OIII": 0.50, "SII": 0.75, "SHO": 0.85, "HOO": 0.65}`
- `@dataclass class FITSContext`:
  - `camera: str` (e.g. `"ZWO ASI294MM Pro"` or `"Unknown Mono"`)
  - `is_asi294mm: bool`
  - `filter_name: str`normalized to one of `"Ha"`, `"OIII"`, `"SII"`, `"SHO"`, `"HOO"`, `"Broadband"`
  - `filter_code: float`
  - `wavelength_nm: float` (`656.28`, `500.7`, `672.4`, or `550.0`)
  - `qe: float`
  - `binning: int` (`1` for unlocked 2.315µm 47MP 12-bit mode, `2` for default 4.63µm 11.7MP 14-bit mode)
  - `pixel_size_um: float` (`2.315` or `4.63`)
  - `gain: int` (default `120` HCG mode)
  - `hcg_active: bool` (`gain >= 120`)
  - `read_noise_e: float` (~`1.8` at Gain 120, `1.3` at Gain 200+, `3.8` below Gain 120)
  - `ccd_temp_c: float`
  - `exposure_s: float`
  - `stack_count: int`
  - `is_linear: bool` (True if sky background median < 0.085 and 99th-50th dynamic ratio indicates unstretched linear FITS)
  - `channels: int` (`1` or `3`)
  - `height: int`
  - `width: int`
  - `bg_median: float`
  - `bg_sigma: float` (robust `1.4826 * MAD`)
- `analyze_fits_context(pixels: np.ndarray, keywords: Any = None, header_dict: Optional[dict] = None) -> FITSContext`
  - Accepts `sirilpy.FKeywords` object OR `astropy.io.fits.Header` / `dict` OR `None`.
- `estimate_local_noise_map(plane2d: np.ndarray, grid_size: int = 32) -> Tuple[np.ndarray, np.ndarray]`
  - Returns `(sigma_map, snr_gate)` as `float32` `(H, W)` arrays in `[0, 1]` scale.
- `simulate_asi294mm_stack(clean2d: np.ndarray, filter_name: str = "OIII", binning: int = 2, gain: int = 120, sub_exposure_s: float = 300.0, n_subs: int = 20, sky_e_per_sub: float = 12.0, signal_peak_e: float = 800.0, rts_hot_prob: float = 0.0012, registration_corr_px: float = 0.65, rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, float]`
  - Simulates realistic stacked ASI294MM Pro narrowband noise: QE-scaled Poisson shot noise + HCG/LCG read noise + `-10°C` dark current + IMX492 RTS telegraph warm-pixel residual speckles + sub-pixel registration (`Lanczos`/Gaussian) spatial noise correlation! Returns `(noisy_plane2d, true_sigma)`.

### 1.2 `rc_astro_siril/mtf_tiling.py`
- `mtf_stretch(image: np.ndarray, target_median: float = 0.20) -> Tuple[np.ndarray, dict]`
  - Handles `2D (H, W)` or `3D (C, H, W)` float32 in `[0, 1]`.
  - Applies exact invertible Midtones Transfer Function per channel with bright-nebula saturation guard (`<1%` pixels above `0.92`). If image is already non-linear (`median >= 0.12`), skips stretch cleanly (`state["stretched"] = False`).
  - Returns `(stretched_float32, mtf_state)`.
- `mtf_unstretch(image: np.ndarray, mtf_state: dict) -> np.ndarray`
  - Exact analytical inverse of `mtf_stretch`, restoring original linear pedestal and median to `<1e-6` precision.
- `tiled_inference(planes_chw: np.ndarray, infer_fn: Callable[[np.ndarray], np.ndarray], tile_size: int = 512, overlap: int = 96, batch_size: int = 4, progress_cb: Optional[Callable[[str, float], None]] = None, cancel_cb: Optional[Callable[[], bool]] = None, stage_label: str = "Inference") -> np.ndarray`
  - `planes_chw`: `(C_in, H, W)` float32.
  - Reflect-pads borders by `overlap // 2` and to multiples of 16, splits into overlapping tiles, blends with smooth 2D raised-cosine (Hann) window weights (strictly `> 0` everywhere, zero tile seams!), batches `batch_size` tiles into `infer_fn(batch_nchw) -> out_nchw`, crops back to `(C_out, H, W)`.

### 1.3 `rc_astro_siril/psf_estimator.py`
- `@dataclass class PSFField`:
  - `fwhm_major: np.ndarray`  # `(H, W)` float32 in pixels (`[1.0, 12.0]`)
  - `fwhm_minor: np.ndarray`  # `(H, W)` float32 in pixels (`[1.0, 12.0]`)
  - `cos2theta: np.ndarray`   # `(H, W)` float32 in `[-1, 1]`
  - `sin2theta: np.ndarray`   # `(H, W)` float32 in `[-1, 1]`
  - `median_fwhm: float`
  - `median_ellipticity: float`  # `1 - minor/major`
  - `num_stars: int`
- `estimate_psf_field(image: np.ndarray, siril_stars: Optional[list] = None, manual_psf_fwhm: Optional[float] = None, grid_n: int = 3) -> PSFField`
  - Works on `2D (H, W)` or `3D (C, H, W)` images. Uses `siril_stars` (`List[PSFStar]`) if provided and `>= 8` unsaturated stars, else fast standalone NumPy/SciPy star peak detector + local 2D second-moment / Moffat fitter, fitting a smooth bilinear/polynomial spatial PSF grid across `(H, W)`.
- `render_elliptical_moffat_kernel(size: int, fwhm_major: float, fwhm_minor: float, theta_rad: float, beta: float = 2.8, coma_strength: float = 0.0, coma_angle: float = 0.0, halo_fraction: float = 0.0, halo_scale: float = 3.5) -> np.ndarray`
  - Normalized (`sum == 1.0`) 2D PSF kernel `(size, size)` float32 for optical aberration & OIII narrowband filter-halo forward modeling.

### 1.4 `rc_astro_siril/architectures.py`
All models use pure PyTorch `nn.Module` (NAFNet SimpleGate + Simplified Channel Attention + multi-scale encoder-decoder skip connections, padding-safe for any `H, W` multiple of 16, ONNX-export friendly):
1. `BlurXNet(in_ch: int = 7, out_ch: int = 1, width: int = 32, enc_blks=(2, 3, 4, 6), mid_blks=4, dec_blks=(2, 2, 2, 2))`
   - Input `7` channels: `[stretched_img, norm_fwhm_maj, norm_fwhm_min, cos2theta, sin2theta, norm_target_fwhm, halo_adj]`, where `norm_fwhm(f) = clip((log2(clip(f,1,12)) - 0) / log2(12), 0, 1)`.
   - Output `2` channels (or `1` residual + `1` star/structure confidence gate -> combined into sharpened `[B, 1, H, W]` output with residual skip connection). Let `forward(x: torch.Tensor) -> torch.Tensor` take `[B, 7, H, W]` and return `[B, 1, H, W]` clean sharpened stretched plane!
2. `NoiseXNet(in_ch: int = 4, out_ch: int = 1, width: int = 40, enc_blks=(2, 3, 4, 6), mid_blks=4, dec_blks=(2, 2, 2, 2))`
   - Input `4` channels: `[stretched_img, sigma_map_stretched, snr_gate, filter_code_map]`.
   - `forward(x: torch.Tensor) -> torch.Tensor` takes `[B, 4, H, W]` and returns `[B, 1, H, W]` denoised stretched plane (`x[:, 0:1] + predicted_residual`).
3. `StarXNet(in_ch: int = 2, out_ch: int = 1, width: int = 36, enc_blks=(2, 3, 4, 6), mid_blks=4, dec_blks=(2, 2, 2, 2))`
   - Input `2` channels: `[stretched_img, macro_bg_lowpass_64px]`.
   - `forward(x: torch.Tensor) -> torch.Tensor` takes `[B, 2, H, W]` with dilated multi-scale context bottleneck and predicts non-negative stellar flux `S_hat = F.softplus(raw_star) * sigmoid(star_mask_gate)`, returning starless stretched plane `torch.clamp(x[:, 0:1] - S_hat, 0.0, 1.0)`! (Guarantees zero artificial brightening and preserves pure background nebula untouched where `star_mask_gate -> 0`!).

### 1.5 `rc_astro_siril/processors.py`
High-level API called by Siril plugins, CLI scripts, and test suites:
- `get_models_dir() -> Path` -> defaults to `Path(r"E:\myAstraAddon\models")`.
- `get_device_info(use_gpu: bool = True) -> dict` -> `{"device": str, "name": str, "backend": "torch" | "onnx" | "cpu", "fp16": bool}`.
- `@dataclass class BlurXParams`:
  - `correct_only: bool = False`
  - `sharpen_stars: float = 0.25`       # `0.00 .. 0.70`
  - `adjust_halos: float = 0.00`        # `-0.50 .. +0.50`
  - `auto_psf: bool = True`
  - `manual_psf_fwhm: float = 3.2`      # `1.0 .. 10.0` px
  - `sharpen_nonstellar: float = 0.75`  # `0.00 .. 1.00`
  - `dark_ringing_guard: bool = True`
  - `tile_size: int = 512`
  - `overlap: int = 96`
  - `use_gpu: bool = True`
- `@dataclass class NoiseXParams`:
  - `denoise: float = 0.90`             # `0.00 .. 1.00`
  - `detail: float = 0.15`              # `0.00 .. 1.00`
  - `filter_override: str = "Auto"`     # `"Auto"`, `"Ha"`, `"OIII"`, `"SII"`, `"SHO"`, `"HOO"`, `"Broadband"`
  - `hot_pixel_rts_clean: bool = True`  # ASI294MM Pro RTS warm-pixel pre-filter
  - `tile_size: int = 512`
  - `overlap: int = 96`
  - `use_gpu: bool = True`
- `@dataclass class StarXParams`:
  - `generate_stars: bool = True`
  - `unscreen_stars: bool = False`      # False = linear subtract `I - N`; True = screen unscreen `(I - N) / max(1 - N, 1e-4)`
  - `large_overlap: bool = True`        # True = 128px overlap + OIII halo macro-context
  - `protect_hii_knots: float = 0.50`   # `0.0 .. 1.0` narrowband HII knot protection sensitivity
  - `tile_size: int = 512`
  - `use_gpu: bool = True`
- `run_blurx(image: np.ndarray, params: BlurXParams = BlurXParams(), fits_ctx: Optional[FITSContext] = None, siril_stars: Optional[list] = None, progress_cb=None, cancel_cb=None) -> Tuple[np.ndarray, dict]`
  - Accepts `2D (H, W)` or `3D (C, H, W)` in `np.float32` or `np.uint16`; returns `(processed_same_shape_and_dtype, info_dict)`.
- `run_noisex(image: np.ndarray, params: NoiseXParams = NoiseXParams(), fits_ctx: Optional[FITSContext] = None, progress_cb=None, cancel_cb=None) -> Tuple[np.ndarray, dict]`
  - Accepts `2D (H, W)` or `3D (C, H, W)` in `np.float32` or `np.uint16`; returns `(processed_same_shape_and_dtype, info_dict)`.
- `run_starx(image: np.ndarray, params: StarXParams = StarXParams(), fits_ctx: Optional[FITSContext] = None, progress_cb=None, cancel_cb=None) -> Tuple[np.ndarray, Optional[np.ndarray], dict]`
  - Accepts `2D (H, W)` or `3D (C, H, W)` in `np.float32` or `np.uint16`; returns `(starless_same_shape_and_dtype, stars_same_shape_and_dtype_or_None, info_dict)`.

---

## 2. Dataset & Sample FITS Layout (`E:\myAstraAddon\datasets\`)
- `E:\myAstraAddon\datasets\raw_fits\*.fits`: Real open-source astronomical deep-sky FITS files downloaded from public astronomy archives (NASA SkyView, STScI, Astropy Data, CDS).
- `E:\myAstraAddon\datasets\narrowband_clean_bank.npz`:
  - `train_patches`: `(N_train, 256, 256)` `float32` in `[0, 1]` (already MTF-normalized `[0, 1]` clean starless narrowband nebula + galaxy + HII knot + Bok globule + shock-filament structures, >= 320 diverse 256x256 patches).
  - `val_patches`: `(N_val, 256, 256)` `float32` in `[0, 1]` (>= 48 held-out patches).
  - `patch_types`: `(N_train,)` string/int tags (`0=Ha_emission`, `1=OIII_shell`, `2=SII_filament`, `3=galaxy_hii_knot`).
- `E:\myAstraAddon\datasets\catalog_stats.json`: Stellar magnitude/flux slope and Sharpless (`sh2.csv`) narrowband target metadata extracted from Siril's real astronomical catalogs.
- `E:\myAstraAddon\datasets\sample_fits\`: Realistic ZWO ASI294MM Pro monochrome & SHO linear `.fit` test frames (`1024x1024` or `1536x1024`, `float32` `[0,1]` with authentic `ZWO ASI294MM Pro` FITS headers: `INSTRUME='ZWO ASI294MM Pro'`, `XBINNING=2`, `YBINNING=2`, `XPIXSZ=4.63`, `YPIXSZ=4.63`, `GAIN=120`, `OFFSET=30`, `CCD-TEMP=-10.0`, `EXPTIME=300.0`, `STACKCNT=24`, `FILTER='Ha'|'OIII'|'SII'`):
  - `ASI294MM_Ha_IC1805_linear.fit` ( plus `_gt_clean.fit` and `_gt_starless.fit` for benchmark verification!)
  - `ASI294MM_OIII_NGC6888_linear.fit` (with realistic OIII bright-star halo + faint outer shell + low-SNR IMX492 noise!)
  - `ASI294MM_SII_M16_linear.fit` (with coma/tracking elongation in corners + ultra-faint SII pillars + RTS warm pixels!)
  - `ASI294MM_SHO_Composite_linear.fit` (3-channel `(3, H, W)` linear SHO stack!)

---

## 3. Trained Model Weights (`E:\myAstraAddon\models\`)
- `E:\myAstraAddon\models\blurx_nb_v1.pt` (and `blurx_nb_v1.onnx`)
- `E:\myAstraAddon\models\noisex_nb_v1.pt` (and `noisex_nb_v1.onnx`)
- `E:\myAstraAddon\models\starx_nb_v1.pt` (and `starx_nb_v1.onnx`)
- `E:\myAstraAddon\models\training_report.json`

---

## 4. Siril 1.4.6 Plugins (`E:\myAstraAddon\siril_plugins\`)
- `RC_BlurXTerminator.py`
- `RC_NoiseXTerminator.py`
- `RC_StarXTerminator.py`
- `RC_Astro_Narrowband_Suite.py`
