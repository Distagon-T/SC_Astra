"""SC Astro — Open-Source Deep-Sky AI Suite for Siril 1.4 (`sc_astro_siril`).

Core physics, invertible MTF + zero-seam tiling, spatially-varying elliptical
Moffat PSF estimator, linear FieldNet & NarrowbandNet, NAFNet neural architectures,
NebulaGlass Studio UI, and high-level BlurX / StarX / NoiseX processors tailored for
ZWO ASI294MM Pro (Sony IMX492) narrowband & broadband imaging across Windows CUDA
and macOS Apple Silicon (M1 / M2 / M3 / M4).
"""

from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .i18n import (
    canonical_preset_key,
    localized_preset_label,
    resolve_initial_language,
    save_language_preference,
    tr,
)
from .mtf_tiling import mtf_stretch, mtf_unstretch, tiled_inference
from .processors import (
    BlurXParams,
    NoiseXParams,
    StarXParams,
    clear_model_cache,
    get_device_info,
    get_models_dir,
    run_blurx,
    run_noisex,
    run_starx,
    recompose_image,
)
from .psf_estimator import (
    PSFField,
    estimate_psf_field,
    normalize_fwhm,
    render_elliptical_moffat_kernel,
)
from .sensor_physics import (
    CHANNEL_WAVELENGTHS_NM,
    DEFAULT_BATCH_SUFFIX_MAP,
    FILTER_CODES,
    FILTER_WAVELENGTHS_NM,
    FITSContext,
    analyze_fits_context,
    clean_rts_warm_pixels,
    detect_specific_channel,
    estimate_asi294mm_read_noise,
    estimate_local_noise_map,
    get_imx492_qe,
    load_imx492_qe_curve,
    match_channel_by_filename_suffix,
    normalize_filter_name,
    parse_custom_suffix_map,
    simulate_asi294mm_stack,
)

__version__ = "4.0.0"

__all__ = [
    "CHANNEL_WAVELENGTHS_NM",
    "FILTER_CODES",
    "FILTER_WAVELENGTHS_NM",
    "FITSContext",
    "analyze_fits_context",
    "clean_rts_warm_pixels",
    "detect_specific_channel",
    "estimate_asi294mm_read_noise",
    "estimate_local_noise_map",
    "get_imx492_qe",
    "load_imx492_qe_curve",
    "normalize_filter_name",
    "simulate_asi294mm_stack",
    "mtf_stretch",
    "mtf_unstretch",
    "tiled_inference",
    "PSFField",
    "estimate_psf_field",
    "normalize_fwhm",
    "render_elliptical_moffat_kernel",
    "BlurXParams",
    "NoiseXParams",
    "StarXParams",
    "clear_model_cache",
    "get_device_info",
    "get_models_dir",
    "run_blurx",
    "run_noisex",
    "run_starx",
    "recompose_image",
]

# Export PyTorch neural architectures when torch is available
try:
    from .architectures import (
        BlurXNet,
        LayerNorm2d,
        MultiScaleDilatedContextBlock,
        NAFBlock,
        NoiseXNet,
        SimpleGate,
        SimplifiedChannelAttention,
        StarXNet,
    )

    __all__.extend(
        [
            "LayerNorm2d",
            "SimpleGate",
            "SimplifiedChannelAttention",
            "NAFBlock",
            "MultiScaleDilatedContextBlock",
            "BlurXNet",
            "NoiseXNet",
            "StarXNet",
        ]
    )
except ImportError:
    pass
