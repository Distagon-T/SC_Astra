#!/usr/bin/env bash
# ==============================================================================
# SC Astro — One-Click macOS Apple Silicon (M1 / M2 / M3 / M4) Installer
# NebulaGlass AI Studio + Linear FieldNet & NarrowbandNet Suite for Siril 1.4.x
# ==============================================================================
set -euo pipefail

export PYTORCH_ENABLE_MPS_FALLBACK=1

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "======================================================================"
echo "      SC Astro — macOS Apple Silicon (M1 / M2 / M3 / M4) Setup        "
echo "======================================================================"
echo "Repository : ${REPO_DIR}"
echo "Arch       : $(uname -m) | Chip: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"

# Locate Siril 1.4's internal Python virtual environment on macOS.
# NOTE: Siril 1.4 on macOS nests its user data under `org.siril.Siril/siril/venv/`
# (or `org.free-astro.Siril/siril/venv/`), NOT directly under `org.siril.Siril/venv/`.
SIRIL_VENV_CANDIDATES=(
  "${HOME}/Library/Application Support/org.siril.Siril/siril/venv/bin/python3"
  "${HOME}/Library/Application Support/org.free-astro.Siril/siril/venv/bin/python3"
  "${HOME}/Library/Application Support/siril/venv/bin/python3"
  "${HOME}/Library/Application Support/org.siril.Siril/venv/bin/python3"
  "${HOME}/Library/Application Support/org.free-astro.Siril/venv/bin/python3"
  "${HOME}/.local/share/siril/venv/bin/python3"
)

SIRIL_PY="${SIRIL_PYTHON:-}"
if [[ -z "${SIRIL_PY}" ]]; then
  for cand in "${SIRIL_VENV_CANDIDATES[@]}"; do
    if [[ -x "${cand}" ]]; then
      SIRIL_PY="${cand}"
      break
    fi
  done
fi

# Dynamic fallback search under ~/Library/Application Support for any Siril venv layout
if [[ -z "${SIRIL_PY}" && -d "${HOME}/Library/Application Support" ]]; then
  SIRIL_PY="$(find "${HOME}/Library/Application Support" -maxdepth 4 -type f -name "python3" -path "*siril*/venv/bin/python3" 2>/dev/null | head -n 1 || true)"
  if [[ -z "${SIRIL_PY}" ]]; then
    SIRIL_PY="$(find "${HOME}/Library/Application Support" -maxdepth 4 -type l -name "python3" -path "*siril*/venv/bin/python3" 2>/dev/null | head -n 1 || true)"
  fi
fi

USING_SIRIL_VENV=1
if [[ -z "${SIRIL_PY}" ]]; then
  USING_SIRIL_VENV=0
  echo "[!] WARNING: Siril 1.4 internal Python venv was NOT found under ~/Library/Application Support!"
  echo "    To let Siril create its venv first: open Siril.app -> Preferences -> Scripts -> Reset Python venv,"
  echo "    restart Siril, then re-run 'bash install_mac_m_series.sh'."
  echo "    (SC_Astro_Studio.py will also auto-install missing packages via sirilpy.ensure_installed() on first launch.)"
  echo "    Falling back to system python3 for standalone setup..."
  SIRIL_PY="$(command -v python3)"
fi

echo "Using Python: ${SIRIL_PY}"

# 1. Install native ARM64 Apple Silicon dependencies (PyTorch Metal MPS + ONNX CoreML + PyQt6 + Astro)
echo "[1/4] Installing ARM64 Apple Silicon dependencies (numpy, scipy, astropy, PyQt6, onnxruntime, torch)..."
"${SIRIL_PY}" -m pip install --upgrade pip
"${SIRIL_PY}" -m pip install numpy scipy astropy PyQt6 onnxruntime torch
"${SIRIL_PY}" -c "import numpy, scipy, astropy, PyQt6; print('  [OK] Core scientific & UI packages verified in:', __import__('sys').executable)"

# Link repository package into Siril's site-packages so `sc_astro_siril` resolves everywhere
SITE_PKGS="$("${SIRIL_PY}" -c 'import site; print(site.getsitepackages()[0])')"
rm -f "${SITE_PKGS}/sc_astra.pth"
echo "${REPO_DIR}" > "${SITE_PKGS}/sc_astro.pth"
echo "Linked ${SITE_PKGS}/sc_astro.pth -> ${REPO_DIR}"

# 2. Verify bundled linear StarX (FieldNet) & Narrowband NoiseX (NarrowbandNet) weights;
#    download optional BlurX / legacy weights from GitHub Releases if not present locally
echo "[2/4] Verifying bundled FieldNet & NarrowbandNet weights in sc_astro_siril/weights/..."
for wf in field_joint.pt field_joint.onnx narrowband.pt narrowband.onnx; do
  if [[ ! -f "${REPO_DIR}/sc_astro_siril/weights/${wf}" ]]; then
    echo "  [ERR] Missing bundled weight: ${REPO_DIR}/sc_astro_siril/weights/${wf}" >&2
    exit 1
  fi
done
echo "  [OK] Bundled FieldNet & NarrowbandNet (.pt + .onnx) weights verified."

if [[ ! -f "${REPO_DIR}/models/blurx_nb_v1.pt" ]]; then
  echo "  Downloading optional BlurX & legacy v4 weights from GitHub Releases..."
  "${SIRIL_PY}" "${REPO_DIR}/download_weights.py" || echo "  [WARN] Optional release weights skipped (StarX & Narrowband NoiseX remain 100% ready)."
else
  echo "  [OK] Optional BlurX / legacy weights already present in models/."
fi

# 3. Smoke-test Apple Silicon Metal MPS / CoreML inference on BOTH newly trained models
echo "[3/4] Verifying Apple Silicon Metal MPS / CoreML inference on FieldNet & NarrowbandNet..."
"${SIRIL_PY}" -c "
import os, sys, numpy as np
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
sys.path.insert(0, '${REPO_DIR}')
from sc_astro_siril import StarXParams, NoiseXParams, get_device_info, run_starx, run_noisex

print('  Active Accelerator:', get_device_info(use_gpu=True))
rng = np.random.default_rng(7)
sample = rng.normal(0.004, 0.00014, (128, 128)).astype(np.float32)
starless, stars, sx_info = run_starx(sample, StarXParams(adaptive=True, generate_stars=True, use_gpu=True, tile_size=128))
den, nx_info = run_noisex(starless, NoiseXParams(adaptive=True, filter_override='OIII', use_gpu=True, hot_pixel_rts_clean=False, tile_size=128))
assert np.isfinite(starless).all() and np.isfinite(den).all()
print('  [OK] FieldNet StarX       :', sx_info['model_version'], '|', sx_info['backend'], '|', sx_info['device'])
print('  [OK] NarrowbandNet NoiseX :', nx_info['model_version'], '|', nx_info['backend'], '|', nx_info['device'])
"

# 4. Register single unified SC_Astro_Studio.py into macOS Siril 1.4 config.1.4.ini
echo "[4/4] Registering SC_Astro_Studio.py into Siril 1.4 Scripts menu..."
"${SIRIL_PY}" "${REPO_DIR}/install_to_siril.py"

echo "======================================================================"
if [[ "${USING_SIRIL_VENV}" -eq 1 ]]; then
  echo "  Done! Siril 1.4 venv configured: ${SIRIL_PY}"
else
  echo "  NOTE: Installed into system Python (${SIRIL_PY}) because Siril's venv was not found yet."
  echo "        On first launch inside Siril.app, SC_Astro_Studio will auto-install dependencies"
  echo "        via sirilpy.ensure_installed(), or re-run 'bash install_mac_m_series.sh' after opening Siril."
fi
echo "  Open Siril.app -> Scripts -> SC_Astro_Studio                        "
echo "  Or launch standalone UI:                                            "
echo "    ${SIRIL_PY} ${REPO_DIR}/siril_plugins/SC_Astro_Studio.py --gui"
echo "======================================================================"
