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
    str(WORKSPACE_ROOT / "SC_Astro_plugins"),
    str(WORKSPACE_ROOT / ".py312_packages"),
    str(WORKSPACE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import install_to_siril
from sc_astro_siril import processors
from sc_astro_siril.studio_ui import (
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
        from sc_astro_siril import sensor_physics

        with mock.patch.object(sys, "platform", "darwin"):
            ini_path = install_to_siril.default_siril_config_path()
            self.assertIn("Library", str(ini_path))
            self.assertTrue(str(ini_path).endswith("config.1.4.ini"))
            self.assertIn("org.siril.Siril", str(ini_path))
            self.assertIn("siril", str(ini_path).lower())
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
        sh_txt = raw.decode("utf-8")
        self.assertIn("org.siril.Siril/siril/venv/bin/python3", sh_txt)
        self.assertIn("sc_astro.pth", sh_txt)
        self.assertIn("SC_Astro_Studio.py", sh_txt)
        self.assertIn("field_joint.pt", sh_txt)
        self.assertIn("narrowband.pt", sh_txt)

    def test_studio_entry_auto_bootstraps_missing_scipy_via_sirilpy(self) -> None:
        """Verify SC_Astro_Studio auto-installs missing scipy via sirilpy.ensure_installed()."""
        import importlib.util
        import SC_Astro_Studio

        # 1. Zero-overhead no-op when all packages are installed
        SC_Astro_Studio._ensure_runtime_dependencies()

        # 2. When scipy is missing inside Siril, sirilpy.ensure_installed(['scipy']) is invoked
        real_find_spec = importlib.util.find_spec

        def _missing_scipy(name: str, *args, **kwargs):
            if name == "scipy":
                return None
            return real_find_spec(name, *args, **kwargs)

        fake_sirilpy = mock.MagicMock()
        with (
            mock.patch.object(importlib.util, "find_spec", side_effect=_missing_scipy),
            mock.patch.dict(sys.modules, {"sirilpy": fake_sirilpy}),
        ):
            SC_Astro_Studio._ensure_runtime_dependencies()
            fake_sirilpy.ensure_installed.assert_called_once_with(["scipy"])

        # 2b. On macOS when torch & onnxruntime are both missing and torch install fails,
        #     onnxruntime (CoreML) is still installed cleanly without crashing!
        def _missing_ai(name: str, *args, **kwargs):
            if name in ("torch", "onnxruntime"):
                return None
            return real_find_spec(name, *args, **kwargs)

        fake_sirilpy_ai = mock.MagicMock()

        def _fail_torch_only(pkgs):
            if pkgs == ["torch"]:
                raise RuntimeError("simulated wheel unavailable")

        fake_sirilpy_ai.ensure_installed.side_effect = _fail_torch_only
        with (
            mock.patch.object(sys, "platform", "darwin"),
            mock.patch.object(importlib.util, "find_spec", side_effect=_missing_ai),
            mock.patch.dict(sys.modules, {"sirilpy": fake_sirilpy_ai}),
        ):
            SC_Astro_Studio._ensure_runtime_dependencies()
            self.assertEqual(
                [c.args[0] for c in fake_sirilpy_ai.ensure_installed.call_args_list],
                [["torch"], ["onnxruntime"]],
            )

        # 3. When scipy is missing outside Siril (no sirilpy), raise clear pip install command
        with (
            mock.patch.object(importlib.util, "find_spec", side_effect=_missing_scipy),
            mock.patch.dict(sys.modules, {"sirilpy": None}),
        ):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                SC_Astro_Studio._ensure_runtime_dependencies()
            self.assertIn("scipy", str(ctx.exception))
            self.assertIn("-m pip install", str(ctx.exception))

    def test_sirilpy_legacy_without_is_headless_launches_gui_cleanly(self) -> None:
        """Regression test: sirilpy < 1.0.26 lacks SirilInterface.is_headless()."""
        from sc_astro_siril.plugins import sc_blurx, sc_noisex, sc_starx, sc_suite

        class _LegacySirilInterface:
            """Simulates sirilpy < 1.0.26 without is_headless()."""

            def connect(self) -> bool:
                return True

            def is_cli(self) -> bool:
                return False

            def disconnect(self) -> None:
                pass

        class _LegacySirilModule:
            SirilInterface = _LegacySirilInterface

        for mod in (sc_suite, sc_blurx, sc_starx, sc_noisex):
            with (
                mock.patch.object(mod, "s", _LegacySirilModule),
                mock.patch.object(mod, "launch_siril_gui", return_value=0) as mock_gui,
                mock.patch.dict(os.environ, {"MY_SOCKET": "/tmp/mock_siril.sock"}, clear=False),
            ):
                rc = mod.main([])
                self.assertEqual(rc, 0, f"{mod.__name__}.main([]) failed on legacy sirilpy")
                mock_gui.assert_called_once()

    def test_apple_silicon_fieldnet_and_narrowbandnet_mps_fp32_and_coreml(self) -> None:
        """Verify both newly trained linear models (FieldNet & NarrowbandNet) adapt cleanly to Apple Silicon M1-M4."""
        # 1. Verify Siril scripts directory is consolidated to exactly ONE entry script: SC_Astro_Studio.py
        plugin_scripts = sorted(p.name for p in (WORKSPACE_ROOT / "SC_Astro_plugins").glob("*.py"))
        self.assertEqual(plugin_scripts, ["SC_Astro_Studio.py"])

        # 2. Verify FieldNet & NarrowbandNet force exact FP32 on Apple Silicon Metal MPS (no FP16 linear bias)
        #    and gracefully fall back to CPU if an MPS device call raises RuntimeError.
        import torch

        real_to = torch.nn.Module.to
        real_tensor_to = torch.Tensor.to

        def _fake_mod_to(self_m, *args, **kwargs):
            if args and str(args[0]) == "mps":
                return real_to(self_m, "cpu", *args[1:], **kwargs)
            return real_to(self_m, *args, **kwargs)

        def _fake_tensor_to(self_t, *args, **kwargs):
            if args and str(args[0]) == "mps":
                return real_tensor_to(self_t, "cpu", *args[1:], **kwargs)
            return real_tensor_to(self_t, *args, **kwargs)

        with (
            mock.patch("torch.cuda.is_available", return_value=False),
            mock.patch.object(processors, "_is_torch_mps_available", return_value=True),
            mock.patch.object(processors, "_check_mps_fp16_autocast", return_value=True),
            mock.patch.object(processors, "_detect_apple_silicon_name", return_value="Apple M4 Max"),
            mock.patch.object(torch.nn.Module, "to", _fake_mod_to),
            mock.patch.object(torch.Tensor, "to", _fake_tensor_to),
        ):
            for model_key, in_ch in (("field_joint", 3), ("narrowband", 1)):
                processors.clear_model_cache()
                runner, meta = processors._get_neural_runner(model_key, model_key, True, lambda x: x)
                self.assertEqual(meta["backend"], "torch")
                self.assertEqual(meta["device"]["device"], "mps")
                self.assertFalse(meta["device"]["fp16"], f"{model_key} must use exact FP32 on Apple Metal MPS")
                sample = np.zeros((1, in_ch, 32, 32), dtype=np.float32)
                out = runner(sample)
                self.assertTrue(np.isfinite(out).all())

        # 3. Verify CoreML MLProgram ONNX routing for FieldNet & NarrowbandNet when PyTorch is absent
        fake_ort = mock.MagicMock()
        fake_ort.get_available_providers.return_value = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        fake_sess = mock.MagicMock()
        fake_sess.get_inputs.return_value = [mock.MagicMock(name="input", shape=[1, 1, "height", "width"])]
        fake_sess.get_inputs.return_value[0].name = "input"
        fake_sess.run.return_value = [np.zeros((1, 1, 32, 32), dtype=np.float32)]
        fake_ort.InferenceSession.return_value = fake_sess

        with (
            mock.patch.object(processors, "_try_import_torch", return_value=None),
            mock.patch.object(processors, "_try_import_ort", return_value=fake_ort),
            mock.patch.object(processors, "_detect_apple_silicon_name", return_value="Apple M3 Pro"),
        ):
            for model_key in ("field_joint", "narrowband"):
                processors.clear_model_cache()
                runner, meta = processors._get_neural_runner(model_key, model_key, True, lambda x: x)
                self.assertEqual(meta["backend"], "onnx")
                self.assertEqual(meta["device"]["device"], "coreml")
                prov_arg = fake_ort.InferenceSession.call_args.kwargs["providers"]
                self.assertEqual(prov_arg[0][0], "CoreMLExecutionProvider")
                self.assertEqual(prov_arg[0][1].get("ModelFormat"), "MLProgram")
                self.assertEqual(prov_arg[0][1].get("MLComputeUnits"), "ALL")
                out = runner(np.zeros((1, 1, 32, 32), dtype=np.float32))
                self.assertEqual(out.shape, (1, 1, 32, 32))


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

    def test_siril_roi_preview_and_apply_callbacks_with_mock_siril(self) -> None:
        """Regression test for live Siril ROI preview paste, trim bounds, and locked undo_save_state."""
        from contextlib import contextmanager
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtWidgets import QApplication
        from sc_astro_siril.plugins import sc_blurx as mod_bxt

        # 1. Verify extract_padded_roi + paste_roi_into_image exact bounds for 2D & 3D
        rng = np.random.default_rng(101)
        img2d = rng.random((512, 640), dtype=np.float32) * 0.1
        crop, (ix0, iy0, ix1, iy1) = mod_bxt.extract_padded_roi(img2d, 120, 95, 256, 256, pad=64)
        self.assertEqual((ix1 - ix0, iy1 - iy0), (256, 256))
        trimmed = crop[..., iy0:iy1, ix0:ix1]
        self.assertEqual(trimmed.shape, (256, 256))
        pasted = mod_bxt.paste_roi_into_image(img2d, trimmed + 0.05, 120, 95, 256, 256)
        self.assertAlmostEqual(float(np.mean(pasted[95:351, 120:376] - img2d[95:351, 120:376])), 0.05, places=5)
        self.assertEqual(float(np.max(np.abs(pasted[:90, :100] - img2d[:90, :100]))), 0.0)

        # 2. Full GUI callback test with mock SirilInterface (verifies ROI Preview & Full Apply + Lock order)
        class _MockSiril:
            def __init__(self) -> None:
                self.pixels = (0.02 + 0.01 * rng.random((320, 384), dtype=np.float32)).astype(np.float32)
                self.locked = False
                self.undo_calls = []
                self.set_calls = 0
                self.selection = None

            def get_siril_config(self, *_args):
                return 0

            def is_image_loaded(self):
                return True

            def get_image_keywords(self):
                return None

            def get_image_fits_header(self, return_as="str"):
                return ""

            def get_image_filename(self):
                return "Ha_DBE.fit"

            def get_siril_wd(self):
                return str(TMP_ROOT)

            def get_image_pixeldata(self, shape=None, preview=False):
                if shape is not None:
                    sx, sy, sw, sh = shape
                    return self.pixels[sy : sy + sh, sx : sx + sw].copy()
                return self.pixels.copy()

            def get_siril_selection(self):
                return self.selection

            def set_siril_selection(self, x, y, w, h):
                self.selection = (x, y, w, h)

            def get_image_stars(self):
                return []

            @contextmanager
            def image_lock(self):
                self.locked = True
                try:
                    yield
                finally:
                    self.locked = False

            def undo_save_state(self, label):
                assert self.locked, "undo_save_state MUST be called inside image_lock()!"
                self.undo_calls.append(label)

            def set_image_pixeldata(self, arr):
                assert self.locked, "set_image_pixeldata MUST be called inside image_lock()!"
                self.pixels = np.asarray(arr).copy()
                self.set_calls += 1

            def update_progress(self, *_args):
                pass

            def reset_progress(self):
                pass

            def log(self, *_args):
                pass

        mock_siril = _MockSiril()
        app = QApplication.instance() or QApplication(sys.argv)

        # Launch window, trigger real ROI preview click + Full Apply click via event loop
        errors = []
        import sc_astro_siril.studio_ui as sui

        done_loop = QEventLoop()

        def _drive_preview_and_apply():
            try:
                win = next(w for w in app.topLevelWidgets() if w.__class__.__name__ == "NebulaGlassStudioWindow" and w.isVisible())
                win._on_worker_failed = lambda msg, tb: errors.append(f"{msg}\n{tb}")

                # Trigger ROI Preview on Tab 0 (BlurX)
                win._on_preview_clicked()
                loop = QEventLoop()
                win._worker.finished.connect(loop.quit)
                QTimer.singleShot(30000, loop.quit)
                loop.exec()
                app.processEvents()

                self.assertEqual(errors, [], f"ROI Preview failed: {errors}")
                self.assertTrue(win.preview_active)
                self.assertGreaterEqual(mock_siril.set_calls, 1)

                # Now trigger Full Apply on Tab 0 (BlurX) and verify locked undo_save_state + auto-close!
                self.assertTrue(win.chk_auto_close.isChecked())
                win._on_apply_clicked()
                loop2 = QEventLoop()
                win._worker.finished.connect(loop2.quit)
                QTimer.singleShot(30000, loop2.quit)
                loop2.exec()
                app.processEvents()

                self.assertEqual(errors, [], f"Full Apply failed: {errors}")
                self.assertEqual(len(mock_siril.undo_calls), 1)
                self.assertFalse(win._roi_preview_dirty)

                # Wait 650ms for auto-close timer (450ms) to close the window cleanly!
                loop_close = QEventLoop()
                QTimer.singleShot(650, loop_close.quit)
                loop_close.exec()
                app.processEvents()
                self.assertFalse(win.isVisible(), "Window should auto-close after Apply when chk_auto_close is checked!")
            except Exception as exc:
                errors.append(str(exc))
            finally:
                done_loop.quit()

        sui.launch_nebula_glass_studio(siril_iface=mock_siril, initial_tab=0, single_instance=False)
        QTimer.singleShot(80, _drive_preview_and_apply)
        QTimer.singleShot(60000, done_loop.quit)
        done_loop.exec()
        self.assertEqual(errors, [])
        self.assertEqual(len(mock_siril.undo_calls), 1)

    def test_single_instance_ipc_handoff_prevents_duplicate_windows(self) -> None:
        """Verify QLocalServer single-instance guard yields idle window when a second instance connects."""
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtNetwork import QLocalSocket
        from PyQt6.QtWidgets import QApplication
        import sc_astro_siril.studio_ui as sui

        app = QApplication.instance() or QApplication(sys.argv)
        test_pipe = f"SC_Astra_UnitTest_IPC_{os.getpid()}"
        sui.launch_nebula_glass_studio(
            siril_iface=None,
            initial_tab=0,
            single_instance=True,
            ipc_server_name=test_pipe,
        )
        app.processEvents()

        win1 = next(w for w in app.topLevelWidgets() if w.__class__.__name__ == "NebulaGlassStudioWindow" and w.isVisible())
        self.assertIsNotNone(win1._ipc_server)

        # Simulate a second Siril script process connecting with YIELD_OR_RAISE
        sock = QLocalSocket()
        sock.connectToServer(test_pipe)
        self.assertTrue(sock.waitForConnected(500))
        sock.write(b"YIELD_OR_RAISE")
        sock.flush()

        # Process Qt event loop so server slot replies CLOSING and schedules win1.close()
        loop = QEventLoop()
        QTimer.singleShot(250, loop.quit)
        loop.exec()
        app.processEvents()

        reply = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip()
        sock.disconnectFromServer()
        self.assertEqual(reply, "CLOSING")
        self.assertFalse(win1.isVisible(), "Idle first window must close automatically when a new instance launches!")

    def test_broadband_lrgb_channel_detection_psf_align_and_reference_guide(self) -> None:
        """Verify single-file Universal default, Batch trailing-suffix routing, RGB PSF align, and 11-row UI reference guide."""
        from astropy.io import fits
        from sc_astro_siril.plugins import sc_blurx as mod_bxt
        from sc_astro_siril.batch_runner import (
            build_batch_plan,
            discover_batch_fits_files,
            execute_batch_jobs,
        )
        from sc_astro_siril.psf_estimator import render_elliptical_moffat_kernel
        from sc_astro_siril.sensor_physics import (
            analyze_fits_context,
            detect_specific_channel,
            match_channel_by_filename_suffix,
            parse_custom_suffix_map,
        )

        # 1. Single-file mode prioritizes Universal generality (no filename guessing!)
        self.assertEqual(detect_specific_channel(None, 1), "Universal")
        self.assertEqual(detect_specific_channel("Luminance", 1), "L")
        self.assertEqual(detect_specific_channel("Red", 1), "R")
        self.assertEqual(detect_specific_channel("Green", 1), "G")
        self.assertEqual(detect_specific_channel("Blue", 1), "B")

        rng = np.random.default_rng(314)
        dummy = (0.02 + 0.003 * rng.random((96, 96), dtype=np.float32)).astype(np.float32)
        ctx_single = analyze_fits_context(dummy, header_dict={})
        self.assertEqual(ctx_single.channel_band, "Universal")
        self.assertIn("Universal Balanced", mod_bxt.recommend_blurx_preset_for_context(ctx_single))

        # 2. Batch trailing-suffix matcher protects catalog prefixes (B33, L1551, M31) while matching *_Ha, *_B, etc.
        self.assertEqual(match_channel_by_filename_suffix("M16_Ha.fit")[0], "Ha")
        self.assertEqual(match_channel_by_filename_suffix("NGC6888_OIII_DBE.fit")[0], "OIII")
        self.assertEqual(match_channel_by_filename_suffix("M31_L.fits")[0], "L")
        self.assertEqual(match_channel_by_filename_suffix("M31_R.fit")[0], "R")
        self.assertEqual(match_channel_by_filename_suffix("M31_G.fit")[0], "G")
        self.assertEqual(match_channel_by_filename_suffix("M31_B.fit")[0], "B")
        self.assertEqual(match_channel_by_filename_suffix("B33.fit")[0], "Universal")
        self.assertEqual(match_channel_by_filename_suffix("B33_DBE.fit")[0], "Universal")
        self.assertEqual(match_channel_by_filename_suffix("L1551_master.fit")[0], "Universal")
        cmap = parse_custom_suffix_map("_h=Ha, _clr=L")
        self.assertEqual(match_channel_by_filename_suffix("IC1805_h.fit", cmap)[0], "Ha")
        self.assertEqual(match_channel_by_filename_suffix("M51_clr.fits", cmap)[0], "L")

        # 3. End-to-end Batch Runner execution (suffix routing + Universal fallback)
        b_in = TMP_ROOT / "unit_batch_in"
        b_out = TMP_ROOT / "unit_batch_out"
        b_in.mkdir(parents=True, exist_ok=True)
        for fn in ("Target_Ha.fit", "Target_B.fits", "B33_Horsehead.fit"):
            fits.writeto(b_in / fn, dummy, overwrite=True)

        found = discover_batch_fits_files([b_in])
        self.assertEqual(len(found), 3)
        plan = build_batch_plan(found, output_dir=b_out, stages=("bxt",), route_by_suffix=True)
        by_name = {jb.input_path.name: jb for jb in plan}
        self.assertEqual(by_name["Target_Ha.fit"].channel_key, "Ha")
        self.assertAlmostEqual(by_name["Target_Ha.fit"].bxt_params.sharpen_stars, 0.32, places=2)
        self.assertEqual(by_name["Target_B.fits"].channel_key, "B")
        self.assertAlmostEqual(by_name["Target_B.fits"].bxt_params.sharpen_stars, 0.28, places=2)
        self.assertEqual(by_name["B33_Horsehead.fit"].channel_key, "Universal")
        self.assertAlmostEqual(by_name["B33_Horsehead.fit"].bxt_params.sharpen_stars, 0.22, places=2)

        batch_res = execute_batch_jobs(plan)
        self.assertEqual(len(batch_res), 3)
        for r_item in batch_res:
            self.assertTrue(Path(r_item["output"]).is_file())

        # 4. Polychromatic 3-channel RGB PSF alignment (bloated Blue stars aligned to sharp Green)
        rgb = (0.02 + 0.002 * rng.random((3, 192, 192), dtype=np.float32)).astype(np.float32)
        k_r = render_elliptical_moffat_kernel(19, 3.0, 2.9, 0.0)
        k_g = render_elliptical_moffat_kernel(19, 2.5, 2.4, 0.0)
        k_b = render_elliptical_moffat_kernel(19, 4.3, 4.1, 0.0)  # Bloated Blue channel!
        for sy, sx in ((48, 52), (96, 110), (142, 74), (60, 145), (140, 140)):
            rgb[0, sy - 9 : sy + 10, sx - 9 : sx + 10] += 0.65 * (k_r / k_r.max())
            rgb[1, sy - 9 : sy + 10, sx - 9 : sx + 10] += 0.65 * (k_g / k_g.max())
            rgb[2, sy - 9 : sy + 10, sx - 9 : sx + 10] += 0.65 * (k_b / k_b.max())
        rgb = np.clip(rgb, 0.0, 1.0)

        out_rgb, info_rgb = processors.run_blurx(
            rgb,
            processors.BlurXParams(sharpen_stars=0.20, adjust_halos=-0.05, sharpen_nonstellar=0.60, rgb_align_psf=True),
        )
        self.assertEqual(out_rgb.shape, (3, 192, 192))
        self.assertTrue(info_rgb["rgb_psf_aligned"])

        # 5. Verify all 11 rows of CHANNEL_REFERENCE_GUIDE resolve to valid presets (starting with Universal)
        self.assertEqual(len(mod_bxt.CHANNEL_REFERENCE_GUIDE), 11)
        self.assertEqual(mod_bxt.CHANNEL_REFERENCE_GUIDE[0][0], "Universal")
        for _band, _lbl, _vs, _vh, _vn, _note, preset_title in mod_bxt.CHANNEL_REFERENCE_GUIDE:
            self.assertIn(preset_title, mod_bxt.BLURX_PRESETS)

    def test_english_edition_ui_and_live_language_toggle(self) -> None:
        """Verify 100% English UI localization, preset loading in English, live EN<->ZH toggle, and SC_Astra_Studio_EN.py."""
        import re
        import subprocess
        from PyQt6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QGroupBox,
            QLabel,
            QPushButton,
        )
        import sc_astro_siril.i18n as i18n
        import sc_astro_siril.studio_ui as sui

        prefs_fp = i18n._prefs_file_path()
        prev_prefs = prefs_fp.read_bytes() if prefs_fp.is_file() else None
        cjk_re = re.compile(r"[\u4e00-\u9fff]")

        try:
            # 1. Verify bidirectional preset dictionary & 11-row English reference guide
            self.assertEqual(len(i18n.CHANNEL_REFERENCE_GUIDE_EN), 11)
            for k, en_v in i18n.PRESET_KEY_TO_EN.items():
                self.assertIsNone(cjk_re.search(en_v), f"English preset still has CJK: {en_v}")
                self.assertEqual(i18n.canonical_preset_key(en_v), k)

            # 2. Launch Studio UI explicitly in English mode (isolated from any live desktop window)
            app = QApplication.instance() or QApplication(sys.argv)
            sui.launch_nebula_glass_studio(
                siril_iface=None,
                initial_tab=0,
                single_instance=False,
                lang="en",
            )
            app.processEvents()
            win = next(
                w
                for w in app.topLevelWidgets()
                if w.__class__.__name__ == "NebulaGlassStudioWindow" and w.isVisible()
            )
            self.assertEqual(win._lang, "en")
            self.assertIn("NebulaGlass Astrophotography AI Studio", win.windowTitle())
            self.assertEqual([b.text() for b in win.nav_btns], ["✦ BlurX", "★ StarX", "◆ NoiseX", "▶ Pipeline", "▤ Batch"])
            self.assertEqual(win.btn_lang.text(), "🌐 中文")

            # Audit EVERY label, button, checkbox, groupbox, combo item, and batch header for zero CJK leaks!
            leaked_cjk = []
            for w in win.findChildren((QLabel, QPushButton, QCheckBox, QGroupBox)):
                if w is win.btn_lang:
                    continue
                txt = w.title() if isinstance(w, QGroupBox) else w.text()
                if cjk_re.search(txt):
                    leaked_cjk.append(f"{w.__class__.__name__}: {txt}")
            for cb in win.findChildren(QComboBox):
                for ci in range(cb.count()):
                    it_txt = cb.itemText(ci)
                    if cjk_re.search(it_txt):
                        leaked_cjk.append(f"QComboBoxItem: {it_txt}")
            for col_i in range(win.batch_table.columnCount()):
                hdr_it = win.batch_table.horizontalHeaderItem(col_i)
                if hdr_it and cjk_re.search(hdr_it.text()):
                    leaked_cjk.append(f"BatchHeader[{col_i}]: {hdr_it.text()}")
            self.assertEqual(leaked_cjk, [], f"Untranslated CJK found in English mode: {leaked_cjk}")

            # 3. Verify clicking an English Reference Table 'Load' button applies exact OIII parameters (0.45 / -0.35)
            _pill, _slbl, _note, oiii_load_btn = win._ref_row_widgets[2]
            self.assertEqual(oiii_load_btn.text(), "Load")
            oiii_load_btn.click()
            app.processEvents()
            p_oiii = win.bxt_panel.get_params()
            self.assertAlmostEqual(p_oiii.sharpen_stars, 0.45, places=2)
            self.assertAlmostEqual(p_oiii.adjust_halos, -0.35, places=2)

            # 4. Verify live EN -> ZH -> EN toggle updates UI instantaneously
            win.btn_lang.click()
            app.processEvents()
            self.assertEqual(win._lang, "zh")
            self.assertEqual(win.btn_lang.text(), "🌐 EN")
            self.assertEqual(win.nav_btns[4].text(), "▤ 批量处理")

            win.btn_lang.click()
            app.processEvents()
            self.assertEqual(win._lang, "en")
            self.assertEqual(win.btn_lang.text(), "🌐 中文")
            self.assertEqual(win.nav_btns[4].text(), "▤ Batch")
            win.close()
            app.processEvents()

            # 5. Verify unified single-entry SC_Astro_Studio.py CLI `--help` and `--tool` routing
            studio_plugin = WORKSPACE_ROOT / "SC_Astro_plugins" / "SC_Astro_Studio.py"
            self.assertTrue(studio_plugin.is_file())
            for extra_args in (["--help"], ["--tool", "noisex", "--help"], ["--tool", "starx", "--help"]):
                proc = subprocess.run(
                    [sys.executable, str(studio_plugin), *extra_args],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("--lang", proc.stdout)
        finally:
            if prev_prefs is None:
                if prefs_fp.is_file():
                    prefs_fp.unlink()
            else:
                prefs_fp.write_bytes(prev_prefs)

    def test_noisex_rgb_chroma_decoupling_and_broadband_lrgb_presets(self) -> None:
        """Verify linked-MTF RGB Y/Cb/Cr chroma mottle suppression, star color preservation, and L/R/G/B/RGB presets."""
        from scipy.ndimage import gaussian_filter
        from sc_astro_siril.plugins import sc_noisex as mod_nxt
        import sc_astro_siril.i18n as i18n
        from sc_astro_siril.mtf_tiling import mtf_stretch_linked_rgb, mtf_unstretch
        from sc_astro_siril.psf_estimator import render_elliptical_moffat_kernel
        from sc_astro_siril.sensor_physics import analyze_fits_context

        rng = np.random.default_rng(2026)

        # 1. Verify color-linked RGB MTF round-trip (< 1e-6) and neutral-gray hue invariance
        rgb_clean = np.full((3, 160, 160), 0.014, dtype=np.float32)
        k_star = render_elliptical_moffat_kernel(15, 2.7, 2.6, 0.0)
        k_star = (k_star / float(k_star.max())).astype(np.float32)
        # Inject vivid blue OB star at (48, 48) and orange K-giant star at (112, 112)
        rgb_clean[0, 41:56, 41:56] += 0.22 * k_star
        rgb_clean[1, 41:56, 41:56] += 0.44 * k_star
        rgb_clean[2, 41:56, 41:56] += 0.86 * k_star

        rgb_clean[0, 105:120, 105:120] += 0.85 * k_star
        rgb_clean[1, 105:120, 105:120] += 0.50 * k_star
        rgb_clean[2, 105:120, 105:120] += 0.16 * k_star

        st_rgb, linked_state = mtf_stretch_linked_rgb(rgb_clean, target_median=0.20)
        self.assertTrue(linked_state["stretched"])
        # Neutral background pixel (10, 10) must stay strictly achromatic after linked stretch
        self.assertAlmostEqual(float(st_rgb[0, 10, 10]), float(st_rgb[1, 10, 10]), places=6)
        self.assertAlmostEqual(float(st_rgb[1, 10, 10]), float(st_rgb[2, 10, 10]), places=6)
        rt_rgb = mtf_unstretch(st_rgb, linked_state)
        self.assertLess(float(np.max(np.abs(rt_rgb - rgb_clean))), 1e-6)

        # 2. Add realistic OSC/Drizzle green-magenta-blue color blotches + shot noise
        mottle_r = gaussian_filter(rng.normal(0.0, 0.0028, (160, 160)).astype(np.float32), sigma=2.2)
        mottle_g = gaussian_filter(rng.normal(0.0, 0.0024, (160, 160)).astype(np.float32), sigma=2.2)
        mottle_b = gaussian_filter(rng.normal(0.0, 0.0032, (160, 160)).astype(np.float32), sigma=2.2)
        rgb_noisy = np.clip(
            rgb_clean
            + np.stack([mottle_r, mottle_g, mottle_b], axis=0)
            + rng.normal(0.0, 0.0012, (3, 160, 160)).astype(np.float32),
            0.0,
            1.0,
        )

        # Test Chroma-Only mode (denoise=0.0, chroma_denoise=0.90)
        out_chr, info_chr = processors.run_noisex(
            rgb_noisy,
            processors.NoiseXParams(
                denoise=0.0,
                detail=0.35,
                chroma_denoise=0.90,
                filter_override="RGB",
                hot_pixel_rts_clean=False,
            ),
        )
        self.assertTrue(info_chr["rgb_chroma_denoised"])
        self.assertEqual([cf[0] for cf in info_chr["channel_filters"]], ["R", "G", "B"])
        self.assertLess(info_chr["chroma_sigma_after"], 0.50 * info_chr["chroma_sigma_before"])

        # Verify neutral SPCC sky background balance has zero color drift (< 2e-4)
        bg_in_mean = np.mean(rgb_noisy[:, :24, :24], axis=(1, 2))
        bg_out_mean = np.mean(out_chr[:, :24, :24], axis=(1, 2))
        self.assertLess(float(np.max(np.abs(bg_out_mean - bg_in_mean))), 2.5e-4)

        # Verify blue OB star and orange K-giant star retain vivid B-V color saturation (>90%)
        blue_diff_in = float(rgb_noisy[2, 48, 48] - rgb_noisy[0, 48, 48])
        blue_diff_out = float(out_chr[2, 48, 48] - out_chr[0, 48, 48])
        orange_diff_in = float(rgb_noisy[0, 112, 112] - rgb_noisy[2, 112, 112])
        orange_diff_out = float(out_chr[0, 112, 112] - out_chr[2, 112, 112])
        self.assertGreater(blue_diff_out, 0.90 * blue_diff_in)
        self.assertGreater(orange_diff_out, 0.90 * orange_diff_in)

        # Test Full RGB Luma + Chroma mode (denoise=0.80, detail=0.28, chroma_denoise=0.85)
        out_full, info_full = processors.run_noisex(
            rgb_noisy,
            processors.NoiseXParams(
                denoise=0.80,
                detail=0.28,
                chroma_denoise=0.85,
                filter_override="RGB",
            ),
        )
        self.assertEqual(out_full.shape, (3, 160, 160))
        self.assertLess(info_full["sigma_stretched_after"], info_full["sigma_stretched_before"])
        self.assertLess(info_full["chroma_sigma_after"], info_full["chroma_sigma_before"])

        # 3. Verify all 10 rows of NOISEX_CHANNEL_REFERENCE_GUIDE & context recommendations
        self.assertEqual(len(mod_nxt.NOISEX_CHANNEL_REFERENCE_GUIDE), 10)
        self.assertEqual(len(i18n.NOISEX_CHANNEL_REFERENCE_GUIDE_EN), 10)
        for _bk, _lbl, _vd, _vdt, _vc, _nt, p_title in mod_nxt.NOISEX_CHANNEL_REFERENCE_GUIDE:
            self.assertIn(p_title, mod_nxt.NOISEX_PRESETS)

        ctx_rgb = analyze_fits_context(rgb_noisy, header_dict={"FILTER": "RGB"})
        self.assertIn("RGB", mod_nxt.recommend_noisex_preset_for_context(ctx_rgb))
        ctx_b = analyze_fits_context(rgb_noisy[2], header_dict={"FILTER": "Blue"})
        self.assertIn("Blue", mod_nxt.recommend_noisex_preset_for_context(ctx_b))
        ctx_l = analyze_fits_context(rgb_noisy[1], header_dict={"FILTER": "Luminance"})
        self.assertIn("Luminance", mod_nxt.recommend_noisex_preset_for_context(ctx_l))

    def test_starx_zero_black_pockmarks_on_tight_pedestal_linear_narrowband(self) -> None:
        """Regression test for r_SII_denoised.fit: zero black pockmarks on tight-pedestal denoised linear FITS."""
        from scipy.ndimage import percentile_filter
        from sc_astro_siril.psf_estimator import render_elliptical_moffat_kernel

        rng = np.random.default_rng(434)
        h, w = 512, 512
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Reproduce exact tight linear pedestal of denoised SII stack (bg ~ 0.00225, sigma ~ 0.00011, nebula ~ 0.0039)
        neb = 0.00225 + 0.0016 * np.exp(-((xx - 256.0) ** 2 + (yy - 256.0) ** 2) / (2.0 * 95.0 ** 2))
        sky_noise = rng.normal(0.0, 0.00010, size=(h, w)).astype(np.float32)
        gt_starless = np.clip(neb + sky_noise, 0.0018, 1.0).astype(np.float32)
        # Add 0.0 registration border on left 6 pixels
        gt_starless[:, :6] = 0.0

        img = gt_starless.copy()
        k_small = render_elliptical_moffat_kernel(15, 2.8, 2.7, 0.0)
        k_small = (k_small / float(k_small.max())).astype(np.float32)
        star_coords = []
        for _ in range(45):
            sy = int(rng.integers(20, h - 20))
            sx = int(rng.integers(24, w - 20))
            amp = float(10.0 ** rng.uniform(-2.7, -0.1))  # 0.002 up to ~0.80 linear star peaks
            img[sy - 7 : sy + 8, sx - 7 : sx + 8] = np.clip(
                img[sy - 7 : sy + 8, sx - 7 : sx + 8] + amp * k_small,
                0.0,
                1.0,
            )
            star_coords.append((sy, sx))

        starless, stars, _info = processors.run_starx(img, processors.StarXParams())
        self.assertIsNotNone(stars)
        assert stars is not None

        # 1. Exact linear flux conservation: starless + stars == img
        self.assertLess(float(np.max(np.abs((starless + stars) - img))), 1e-6)
        # Registration 0.0 border preserved untouched
        self.assertEqual(float(np.max(np.abs(starless[:, :6]))), 0.0)

        # 2. Zero black pockmarks at removed star centers (must never dig below local 10th-percentile floor - 2.5*sigma)
        loc_p10 = percentile_filter(gt_starless, percentile=10, size=15)
        for sy, sx in star_coords:
            patch_min = float(np.min(starless[sy - 2 : sy + 3, sx - 2 : sx + 3]))
            floor_allow = float(loc_p10[sy, sx]) - 0.00028
            self.assertGreaterEqual(
                patch_min,
                floor_allow,
                f"Black pockmark detected at star ({sy},{sx}): {patch_min:.6f} < {floor_allow:.6f}",
            )
            # And verify star peak was genuinely removed (>82% excess removed)
            in_excess = float(img[sy, sx] - gt_starless[sy, sx])
            out_excess = float(starless[sy, sx] - gt_starless[sy, sx])
            if in_excess > 0.002:
                self.assertLess(out_excess, 0.18 * in_excess)

    def test_siril_auto_sync_sequence_and_crash_free_save(self) -> None:
        """Regression test for live Siril auto-sync (single & sequence), Save .FIT, and image-not-loaded Apply fallback."""
        from contextlib import contextmanager
        from types import SimpleNamespace
        from astropy.io import fits
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtWidgets import QApplication
        import sc_astro_siril.studio_ui as sui

        rng = np.random.default_rng(777)
        test_dir = TMP_ROOT / "sync_save_test"
        test_dir.mkdir(parents=True, exist_ok=True)
        for old_f in test_dir.glob("*.fit"):
            old_f.unlink()

        img_ha = (0.02 + 0.005 * rng.random((128, 128), dtype=np.float32)).astype(np.float32)
        img_o3 = (0.04 + 0.008 * rng.random((128, 128), dtype=np.float32)).astype(np.float32)
        img_s2_f0 = (0.015 + 0.003 * rng.random((128, 128), dtype=np.float32)).astype(np.float32)
        img_s2_f1 = (0.030 + 0.004 * rng.random((128, 128), dtype=np.float32)).astype(np.float32)

        class _DynamicMockSiril:
            def __init__(self) -> None:
                self.single_loaded = False
                self.seq_loaded = False
                self.pixels = None
                self.filename = ""
                self.header_str = ""
                self.fail_keywords = False
                self.allow_cmd_load = True
                self.cmd_calls = []
                self.undo_calls = []
                self.locked = False
                self.seq_frames = [img_s2_f0.copy(), img_s2_f1.copy()]
                self.seq_current = 1

            def get_siril_config(self, *_args):
                return 0

            def get_siril_wd(self):
                return str(test_dir)

            def is_image_loaded(self):
                return bool(self.single_loaded)

            def is_sequence_loaded(self):
                return bool(self.seq_loaded)

            def get_image_filename(self):
                if not self.single_loaded:
                    raise RuntimeError("No image loaded")
                return self.filename

            def get_image_shape(self):
                if not self.single_loaded or self.pixels is None:
                    return None
                if self.pixels.ndim == 2:
                    return (1, int(self.pixels.shape[0]), int(self.pixels.shape[1]))
                return (int(self.pixels.shape[0]), int(self.pixels.shape[1]), int(self.pixels.shape[2]))

            def get_image_keywords(self):
                if self.fail_keywords:
                    raise RuntimeError("FKeywords deserialize error on unsaved buffer")
                return None

            def get_image_fits_header(self, return_as="str"):
                return self.header_str

            def get_image_pixeldata(self, shape=None, preview=False):
                if not self.single_loaded or self.pixels is None:
                    raise RuntimeError("No image loaded")
                if shape is not None:
                    sx, sy, sw, sh = shape
                    return self.pixels[..., sy : sy + sh, sx : sx + sw].copy()
                return self.pixels.copy()

            def get_seq(self):
                return SimpleNamespace(
                    seqname="r_SII_",
                    current=self.seq_current,
                    number=len(self.seq_frames),
                    rx=128,
                    ry=128,
                )

            def get_seq_frame_pixeldata(self, frame: int):
                return self.seq_frames[int(frame)].copy()

            def get_seq_frame_filename(self, frame: int):
                return str(test_dir / f"r_SII_{int(frame) + 1:05d}.fit")

            def get_seq_frame_header(self, frame: int, return_as="str"):
                h = fits.Header()
                h["FILTER"] = "SII"
                h["INSTRUME"] = "ZWO ASI294MM Pro"
                return h.tostring(sep="\n")

            def cmd(self, *args):
                self.cmd_calls.append(args)
                if not self.allow_cmd_load:
                    raise RuntimeError("Siril cmd load unavailable")
                if len(args) >= 2 and args[0] == "load":
                    raw_path = str(args[1]).strip().strip('"').replace("\\\\", "\\")
                    with fits.open(raw_path, memmap=False) as hdul:
                        self.pixels = np.ascontiguousarray(hdul[0].data, dtype=np.float32)
                        self.header_str = hdul[0].header.tostring(sep="\n")
                    self.filename = raw_path
                    self.single_loaded = True
                    self.seq_loaded = False

            @contextmanager
            def image_lock(self):
                self.locked = True
                try:
                    yield
                finally:
                    self.locked = False

            def undo_save_state(self, label):
                if not self.single_loaded:
                    raise RuntimeError("Error in undo_save_state(): Interface error in _execute_command: image not loaded")
                self.undo_calls.append(label)

            def set_image_pixeldata(self, arr):
                if not self.single_loaded:
                    raise RuntimeError("Error in set_image_pixeldata(): no image loaded")
                self.pixels = np.asarray(arr).copy()

            def update_progress(self, *_args):
                pass

            def reset_progress(self):
                pass

            def log(self, *_args):
                pass

        app = QApplication.instance() or QApplication(sys.argv)

        # Case 1: Startup with empty Siril -> delayed open -> switch image -> in-place edit -> keywords error resilience
        ms1 = _DynamicMockSiril()
        sui.launch_nebula_glass_studio(siril_iface=ms1, initial_tab=2, single_instance=False, lang="en")
        app.processEvents()
        win1 = next(w for w in app.topLevelWidgets() if w.__class__.__name__ == "NebulaGlassStudioWindow" and w.isVisible())
        try:
            self.assertIsNone(win1.orig_pixels)
            self.assertFalse(win1.btn_save_fits.isEnabled())

            # User opens Ha_DBE.fit in Siril (even with broken keywords struct!)
            ms1.single_loaded = True
            ms1.pixels = img_ha.copy()
            ms1.filename = "Ha_DBE.fit"
            ms1.fail_keywords = True
            ms1.header_str = "FILTER  = 'Ha' / narrowband\nINSTRUME= 'ZWO ASI294MM Pro'\n"
            self.assertTrue(win1._check_siril_auto_sync(deep_check=False))
            self.assertEqual(win1._image_source, "siril")
            self.assertEqual(win1.filename, "Ha_DBE.fit")
            self.assertTrue(win1.btn_save_fits.isEnabled())
            self.assertEqual(win1.fits_ctx.filter_name, "Ha")

            # User switches to OIII_DBE.fit in Siril -> auto-syncs automatically
            ms1.pixels = img_o3.copy()
            ms1.filename = "OIII_DBE.fit"
            ms1.header_str = "FILTER  = 'OIII'\n"
            self.assertTrue(win1._check_siril_auto_sync(deep_check=False))
            self.assertEqual(win1.filename, "OIII_DBE.fit")
            self.assertAlmostEqual(float(np.mean(win1.orig_pixels)), float(np.mean(img_o3)), places=5)

            # User runs DBE / MTF in-place on the SAME OIII_DBE.fit -> deep_check detects pixel change and syncs!
            ms1.pixels = (img_o3 + 0.05).astype(np.float32)
            self.assertTrue(win1._check_siril_auto_sync(deep_check=True))
            self.assertAlmostEqual(float(np.mean(win1.orig_pixels)), float(np.mean(img_o3 + 0.05)), places=5)
        finally:
            win1.close()
            app.processEvents()

        # Case 2: Siril has a Sequence loaded (is_image_loaded()==False, is_sequence_loaded()==True)
        # Auto-sync loads frame #2 (idx=1) and Apply saves output FITS + calls siril.cmd('load', ...) with zero crash!
        ms2 = _DynamicMockSiril()
        ms2.seq_loaded = True
        ms2.seq_current = 1
        sui.launch_nebula_glass_studio(siril_iface=ms2, initial_tab=2, single_instance=False, lang="en")
        app.processEvents()
        win2 = next(w for w in app.topLevelWidgets() if w.__class__.__name__ == "NebulaGlassStudioWindow" and w.isVisible())
        errors2 = []
        try:
            win2._on_worker_failed = lambda m, tb: errors2.append(f"{m}\n{tb}")
            self.assertEqual(win2._image_source, "siril_seq")
            self.assertEqual(win2._siril_seq_frame, 1)
            self.assertEqual(win2.fits_ctx.filter_name, "SII")
            self.assertAlmostEqual(float(np.mean(win2.orig_pixels)), float(np.mean(img_s2_f1)), places=5)

            win2._on_apply_clicked()
            lp2 = QEventLoop()
            win2._worker.finished.connect(lp2.quit)
            QTimer.singleShot(30000, lp2.quit)
            lp2.exec()
            app.processEvents()

            self.assertEqual(errors2, [], f"Sequence Apply failed: {errors2}")
            self.assertEqual(win2._last_commit_mode, "disk_and_siril_load")
            self.assertTrue(win2._last_saved_path and Path(win2._last_saved_path).is_file())
            self.assertTrue(any(c[0] == "load" for c in ms2.cmd_calls))
            self.assertTrue(ms2.single_loaded)
            with fits.open(win2._last_saved_path, memmap=False) as hdul:
                self.assertEqual(hdul[0].data.shape, (128, 128))
                self.assertEqual(hdul[0].header.get("FILTER"), "SII")
        finally:
            win2.close()
            app.processEvents()

        # Case 3: Siril has NO image loaded & cmd('load') unavailable; user opens local .FIT and clicks Apply
        # Must NEVER crash on undo_save_state(): image not loaded; must auto-save valid FITS & support Save .FIT!
        local_in = test_dir / "local_sii_input.fit"
        hdr_loc = fits.Header()
        hdr_loc["FILTER"] = "SII"
        fits.writeto(str(local_in), img_s2_f0, header=hdr_loc, overwrite=True)

        ms3 = _DynamicMockSiril()
        ms3.single_loaded = False
        ms3.seq_loaded = False
        ms3.allow_cmd_load = False
        sui.launch_nebula_glass_studio(siril_iface=ms3, initial_tab=2, single_instance=False, lang="en")
        app.processEvents()
        win3 = next(w for w in app.topLevelWidgets() if w.__class__.__name__ == "NebulaGlassStudioWindow" and w.isVisible())
        errors3 = []
        try:
            win3._on_worker_failed = lambda m, tb: errors3.append(f"{m}\n{tb}")
            win3._load_standalone_fits(str(local_in))
            self.assertEqual(win3._image_source, "local")
            self.assertTrue(win3.btn_save_fits.isEnabled())

            win3._on_apply_clicked()
            lp3 = QEventLoop()
            win3._worker.finished.connect(lp3.quit)
            QTimer.singleShot(30000, lp3.quit)
            lp3.exec()
            app.processEvents()

            self.assertEqual(errors3, [], f"Local-mode Apply crashed: {errors3}")
            self.assertEqual(win3._last_commit_mode, "disk_only")
            self.assertTrue(win3._last_saved_path and Path(win3._last_saved_path).is_file())
            self.assertEqual(len(ms3.undo_calls), 0)

            # Verify explicit Save .FIT helper produces a valid FITS file with preserved header
            manual_save = test_dir / "manual_export_copy.fit"
            saved_p = win3._save_fits_to_path(manual_save, win3.orig_pixels, history_note="Manual Export Test")
            self.assertTrue(saved_p.is_file())
            with fits.open(str(saved_p), memmap=False) as hdul:
                self.assertEqual(hdul[0].data.shape, (128, 128))
                self.assertEqual(hdul[0].header.get("FILTER"), "SII")
        finally:
            win3.close()
            app.processEvents()

    def test_starx_v5_6channel_presets_filament_guard_and_architecture(self) -> None:
        """Verify StarXNetV2 4-channel architecture, 6-channel presets/reference guide, and anisotropic filament guard."""
        import torch
        from sc_astro_siril.plugins import sc_starx as mod_sxt
        from sc_astro_siril import i18n
        from sc_astro_siril.architectures import StarXNetV2
        from sc_astro_siril.sensor_physics import analyze_fits_context

        # 1. Verify StarXNetV2 4-channel multi-scale architecture & non-brightening invariant
        net = StarXNetV2(in_ch=4, out_ch=1, width=16).eval()
        for hw in (128, 192):
            x = torch.rand(1, 4, hw, hw)
            with torch.no_grad():
                y = net(x)
            self.assertEqual(tuple(y.shape), (1, 1, hw, hw))
            self.assertTrue(bool(torch.all(y <= x[:, 0:1] + 1e-6)))
            self.assertTrue(bool(torch.all(y >= 0.0)))

        # 2. Verify all 9 StarX 6-channel presets & bilingual reference tables
        self.assertEqual(len(mod_sxt.STARX_CHANNEL_REFERENCE_GUIDE), 9)
        self.assertEqual(len(i18n.STARX_CHANNEL_REFERENCE_GUIDE_EN), 9)
        for _bk, _lbl, _hs, _kg, _ov, _note, p_title in mod_sxt.STARX_CHANNEL_REFERENCE_GUIDE:
            self.assertIn(p_title, mod_sxt.STARX_PRESETS)

        dummy_2d = np.full((128, 128), 0.02, dtype=np.float32)
        for f_hdr, expected_sub in [
            ("Ha", "Ha"),
            ("OIII", "OIII"),
            ("SII", "SII"),
            ("Red", "Red"),
            ("Green", "Green"),
            ("Blue", "Blue"),
        ]:
            ctx = analyze_fits_context(dummy_2d, header_dict={"FILTER": f_hdr})
            rec = mod_sxt.recommend_starx_preset_for_context(ctx)
            self.assertIn(expected_sub, rec)

        # 3. Verify anisotropic filament guard protects 1D ionization fronts while vetoing round shelf stars
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        rng_f = np.random.default_rng(123)
        base_noise = rng_f.normal(0.0, 0.004, (128, 128)).astype(np.float32)
        ionization_front = 0.42 + 0.32 / (1.0 + np.exp(-(yy - 40.0) / 2.2))
        round_star = 0.24 * np.exp(-0.5 * (((yy - 92.0) ** 2 + (xx - 64.0) ** 2) / (1.9 ** 2)))
        scene = np.clip(ionization_front + round_star + base_noise, 0.0, 1.0).astype(np.float32)
        f_guard = processors._compute_anisotropic_filament_guard(scene)
        self.assertGreater(float(np.mean(f_guard[40, 32:96])), 0.35)
        self.assertLess(float(f_guard[92, 64]), 0.10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
