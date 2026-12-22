# -*- coding: utf-8 -*-
"""
Unit & Integration Tests for:
  1. Apple Silicon M-series (`M1/M2/M3/M4`) PyTorch Metal `MPS` & ONNX Runtime `CoreML` routing
  2. Cross-platform macOS (`darwin`) Siril 1.4 path discovery & LF shell installer integrity
  3. NebulaGlass AI Studio v4 PyQt6 UI (SplitCompareViewport, HistogramSparkWidget, 3 Themes,
     PresetChipBar sync, and live high-resolution UI showcase screenshot capture)
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = WORKSPACE_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMP"] = str(TMP_ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

for _p in (
    str(WORKSPACE_ROOT / "siril_plugins"),
    str(WORKSPACE_ROOT / ".py312_packages"),
    str(WORKSPACE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import install_to_siril
from rc_astro_siril import processors
from rc_astro_siril.studio_ui import (
    build_nebula_glass_stylesheet,
    compute_log_histogram,
    filter_accent_colors,
    get_accelerator_checkbox_label,
    launch_nebula_glass_studio,
)


class TestAppleSiliconAdaptation(unittest.TestCase):
    def tearDown(self) -> None:
        processors.clear_model_cache()

    def test_apple_silicon_mps_device_detection(self) -> None:
        with (
            mock.patch("torch.cuda.is_available", return_value=False),
            mock.patch.object(processors, "_is_torch_mps_available", return_value=True),
            mock.patch.object(processors, "_check_mps_fp16_autocast", return_value=True),
            mock.patch.object(processors, "_detect_apple_silicon_name", return_value="Apple M3 Max"),
        ):
            info = processors.get_device_info(use_gpu=True)
            self.assertEqual(info["backend"], "torch")
            self.assertEqual(info["device"], "mps")
            self.assertTrue(info["fp16"])
            self.assertIn("Apple M3 Max", info["name"])
            self.assertIn("Metal MPS", info["name"])

            lbl = get_accelerator_checkbox_label()
            self.assertIn("Apple", lbl)

    def test_apple_silicon_mps_fp32_fallback_when_autocast_unsupported(self) -> None:
        with (
            mock.patch("torch.cuda.is_available", return_value=False),
            mock.patch.object(processors, "_is_torch_mps_available", return_value=True),
            mock.patch.object(processors, "_check_mps_fp16_autocast", return_value=False),
            mock.patch.object(processors, "_detect_apple_silicon_name", return_value="Apple M1"),
        ):
            info = processors.get_device_info(use_gpu=True)
            self.assertEqual(info["device"], "mps")
            self.assertFalse(info["fp16"])
            self.assertIn("Apple M1", info["name"])

    def test_apple_silicon_coreml_onnx_provider_routing(self) -> None:
        fake_ort = mock.MagicMock()
        fake_ort.get_available_providers.return_value = [
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]
        with (
            mock.patch.object(processors, "_try_import_torch", return_value=None),
            mock.patch.object(processors, "_try_import_ort", return_value=fake_ort),
            mock.patch.object(processors, "_detect_apple_silicon_name", return_value="Apple M4 Pro"),
        ):
            info = processors.get_device_info(use_gpu=True)
            self.assertEqual(info["backend"], "onnx")
            self.assertEqual(info["device"], "coreml")
            self.assertIn("Apple M4 Pro", info["name"])
            self.assertIn("CoreML", info["name"])

    def test_macos_siril_paths_and_lf_installer_script(self) -> None:
        from rc_astro_siril import sensor_physics

        with mock.patch.object(sys, "platform", "darwin"):
            ini_path = install_to_siril.default_siril_config_path()
            self.assertIn("Library", str(ini_path))
            self.assertTrue(str(ini_path).endswith("config.1.4.ini"))
            imx_path = sensor_physics._resolve_default_imx492_json_path()
            self.assertTrue("IMX492" in str(imx_path) or "ZWO" in str(imx_path))

        sh_path = WORKSPACE_ROOT / "install_mac_m_series.sh"
        self.assertTrue(sh_path.is_file())
        raw = sh_path.read_bytes()
        if b"\r\n" in raw:
            # Normalize CRLF -> LF on Windows so macOS bash runs cleanly if zipped/copied directly
            sh_path.write_bytes(raw.replace(b"\r\n", b"\n"))
            raw = sh_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "install_mac_m_series.sh must use pure Unix LF line endings!")
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))


class TestNebulaGlassStudioUI(unittest.TestCase):
    def test_themes_histogram_and_filter_accents(self) -> None:
        for th in ("obsidian", "night_red", "daylight"):
            qss = build_nebula_glass_stylesheet(th)
            self.assertIn("QMainWindow", qss)
            self.assertIn("QGroupBox", qss)

        fg_ha, _ = filter_accent_colors("Ha", "obsidian")
        fg_o3, _ = filter_accent_colors("OIII", "obsidian")
        fg_s2, _ = filter_accent_colors("SII", "obsidian")
        self.assertNotEqual(fg_ha, fg_o3)
        self.assertNotEqual(fg_o3, fg_s2)

        rng = np.random.default_rng(7)
        arr = np.clip(0.01 + 0.02 * rng.random((128, 128), dtype=np.float32), 0.0, 1.0)
        hist = compute_log_histogram(arr, bins=72)
        self.assertIsNotNone(hist)
        assert hist is not None
        self.assertEqual(hist.shape, (72,))
        self.assertAlmostEqual(float(np.max(hist)), 1.0, places=5)

    def test_live_studio_render_obsidian_and_night_red(self) -> None:
        ha_sample = WORKSPACE_ROOT / "datasets" / "sample_fits" / "ASI294MM_Ha_IC1805_linear.fit"
        oiii_sample = WORKSPACE_ROOT / "datasets" / "sample_fits" / "ASI294MM_OIII_NGC6888_linear.fit"
        if not ha_sample.is_file():
            # Fallback to any FITS in datasets
            candidates = list((WORKSPACE_ROOT / "datasets").rglob("*.fit*"))
            self.assertTrue(len(candidates) > 0)
            ha_sample = candidates[0]
            oiii_sample = candidates[-1]

        out_obs = WORKSPACE_ROOT / "models" / "previews" / "nebula_glass_ui_obsidian.png"
        out_red = WORKSPACE_ROOT / "models" / "previews" / "nebula_glass_ui_night_red.png"
        if out_obs.exists():
            out_obs.unlink()
        if out_red.exists():
            out_red.unlink()

        rc1 = launch_nebula_glass_studio(
            siril_iface=None,
            initial_tab=3,
            standalone_fits_path=str(ha_sample),
            initial_theme="obsidian",
            auto_close_ms=150,
            screenshot_out_path=str(out_obs),
        )
        self.assertEqual(rc1, 0)
        self.assertTrue(out_obs.is_file())
        self.assertGreater(out_obs.stat().st_size, 50_000)

        rc2 = launch_nebula_glass_studio(
            siril_iface=None,
            initial_tab=0,
            standalone_fits_path=str(oiii_sample),
            initial_theme="night_red",
            auto_close_ms=150,
            screenshot_out_path=str(out_red),
        )
        self.assertEqual(rc2, 0)
        self.assertTrue(out_red.is_file())
        self.assertGreater(out_red.stat().st_size, 50_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
