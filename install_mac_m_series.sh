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

if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  echo "[!] Please run WITHOUT sudo (bash install_mac_m_series.sh)."
  echo "    Running with sudo does not bypass macOS Launch Constraints and may"
  echo "    leave root-owned files inside ~/Library/Application Support."
fi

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
  SIRIL_PY="$(find "${HOME}/Library/Application Support" -maxdepth 4 \( -type f -o -type l \) -name "python3" -path "*siril*/venv/bin/python3" 2>/dev/null | head -n 1 || true)"
fi

HOST_PY="$(command -v python3 || true)"
SIRIL_VENV_ROOT=""
USING_SIRIL_VENV=0
SIRIL_VENV_EXEC_OK=0

if [[ -n "${SIRIL_PY}" ]]; then
  USING_SIRIL_VENV=1
  SIRIL_VENV_ROOT="$(cd "$(dirname "${SIRIL_PY}")/.." && pwd)"
  echo "Found Siril Python : ${SIRIL_PY}"
  # Probe safely (outside `set -e`): on macOS Sonoma/Sequoia Apple Silicon, AMFI
  # Launch Constraints often kill (SIGKILL / Killed: 9) Siril.app's bundled Python
  # when spawned from an external Terminal instead of from inside Siril.app.
  if "${SIRIL_PY}" -c "import sys" >/dev/null 2>&1; then
    SIRIL_VENV_EXEC_OK=1
  else
    SIRIL_VENV_EXEC_OK=0
  fi
else
  echo "[!] Siril 1.4 internal Python venv was not found yet under ~/Library/Application Support."
fi

# Helper: write sc_astro.pth into Siril's site-packages without needing to execute SIRIL_PY
link_pth_in_venv() {
  local venv_root="$1"
  local linked=0
  for sp in "${venv_root}"/lib/python*/site-packages; do
    if [[ -d "${sp}" ]]; then
      rm -f "${sp}/sc_astra.pth"
      echo "${REPO_DIR}" > "${sp}/sc_astro.pth"
      echo "  [OK] Linked ${sp}/sc_astro.pth -> ${REPO_DIR}"
      linked=1
    fi
  done
  return $((linked == 0))
}

# ------------------------------------------------------------------------------
# Step 1: Configure dependencies & link repository package
# ------------------------------------------------------------------------------
if [[ "${USING_SIRIL_VENV}" -eq 1 && "${SIRIL_VENV_EXEC_OK}" -eq 1 ]]; then
  echo "[1/4] Installing ARM64 Apple Silicon dependencies into Siril 1.4 venv..."
  "${SIRIL_PY}" -m pip install --upgrade pip || true
  "${SIRIL_PY}" -m pip install numpy scipy astropy PyQt6 onnxruntime torch
  "${SIRIL_PY}" -c "import numpy, scipy, astropy, PyQt6; print('  [OK] Core scientific & UI packages verified in:', __import__('sys').executable)"
  link_pth_in_venv "${SIRIL_VENV_ROOT}" || {
    SITE_PKGS="$("${SIRIL_PY}" -c 'import site; print(site.getsitepackages()[0])')"
    rm -f "${SITE_PKGS}/sc_astra.pth"
    echo "${REPO_DIR}" > "${SITE_PKGS}/sc_astro.pth"
    echo "  [OK] Linked ${SITE_PKGS}/sc_astro.pth -> ${REPO_DIR}"
  }
  UTIL_PY="${SIRIL_PY}"
elif [[ "${USING_SIRIL_VENV}" -eq 1 && "${SIRIL_VENV_EXEC_OK}" -eq 0 ]]; then
  echo "[1/4] Detected macOS Launch Constraint (SIGKILL / Killed: 9) when calling Siril's"
  echo "      bundled Python directly from Terminal — this is normal on Apple Silicon macOS!"
  echo "      Skipping external pip call; Siril.app itself is authorized to run its venv and"
  echo "      SC_Astro_Studio.py will auto-install scipy/astropy/PyQt6/torch/onnxruntime"
  echo "      via sirilpy.ensure_installed() on its first launch inside Siril.app."
  link_pth_in_venv "${SIRIL_VENV_ROOT}" || true
  UTIL_PY="${HOST_PY}"
else
  echo "[1/4] Siril venv not initialized yet; using system python3 (${HOST_PY}) for registration..."
  UTIL_PY="${HOST_PY}"
fi

if [[ -z "${UTIL_PY}" ]]; then
  echo "[ERR] No runnable python3 found on PATH." >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# Step 2: Verify bundled linear StarX (FieldNet) & Narrowband NoiseX weights
# ------------------------------------------------------------------------------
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
  "${UTIL_PY}" "${REPO_DIR}/download_weights.py" || echo "  [WARN] Optional release weights skipped (StarX & Narrowband NoiseX remain 100% ready)."
else
  echo "  [OK] Optional BlurX / legacy weights already present in models/."
fi

# ------------------------------------------------------------------------------
# Step 3: Smoke-test Apple Silicon Metal MPS / CoreML inference (when executable)
# ------------------------------------------------------------------------------
if [[ "${USING_SIRIL_VENV}" -eq 1 && "${SIRIL_VENV_EXEC_OK}" -eq 1 ]]; then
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
else
  echo "[3/4] Skipping external Terminal smoke-test (Siril.app will auto-install & verify on first launch)."
fi

# ------------------------------------------------------------------------------
# Step 4: Register single unified SC_Astro_Studio.py into macOS Siril 1.4
# ------------------------------------------------------------------------------
echo "[4/4] Registering SC_Astro_Studio.py into Siril 1.4 Scripts menu..."
"${UTIL_PY}" "${REPO_DIR}/install_to_siril.py"

echo "======================================================================"
if [[ "${USING_SIRIL_VENV}" -eq 1 && "${SIRIL_VENV_EXEC_OK}" -eq 1 ]]; then
  echo "  Done! Siril 1.4 venv configured: ${SIRIL_PY}"
  echo "  Open Siril.app -> Scripts -> SC_Astro_Studio"
else
  echo "  Done! SC_Astro_Studio.py is registered in Siril 1.4!"
  echo "  Next step: Open Siril.app -> Scripts -> SC_Astro_Studio"
  echo "  On first launch inside Siril.app, missing Python packages (scipy,"
  echo "  astropy, PyQt6, torch Metal MPS / onnxruntime CoreML) will be"
  echo "  installed automatically into Siril's own venv — watch Siril's Console."
fi
echo "======================================================================"
