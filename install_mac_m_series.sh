#!/usr/bin/env bash
# ==============================================================================
# SC_Astra v4 — One-Click macOS Apple Silicon (M1 / M2 / M3 / M4) Installer
# NebulaGlass AI Studio & Narrowband Neural Suite for Siril 1.4.x
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "======================================================================"
echo "     SC_Astra v4 — macOS Apple Silicon (M1 / M2 / M3 / M4) Setup     "
echo "======================================================================"
echo "Repository : ${REPO_DIR}"
echo "Arch       : $(uname -m) | Chip: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"

# Locate Siril 1.4's internal Python virtual environment on macOS
SIRIL_VENV_CANDIDATES=(
  "${HOME}/Library/Application Support/org.siril.Siril/venv/bin/python3"
  "${HOME}/Library/Application Support/siril/venv/bin/python3"
  "${HOME}/.local/share/siril/venv/bin/python3"
)

SIRIL_PY=""
for cand in "${SIRIL_VENV_CANDIDATES[@]}"; do
  if [[ -x "${cand}" ]]; then
    SIRIL_PY="${cand}"
    break
  fi
done

if [[ -z "${SIRIL_PY}" ]]; then
  echo "[!] Siril 1.4 internal venv not found yet."
  echo "    Tip: Open Siril.app -> Scripts -> Get Scripts once so Siril initializes its Python venv,"
  echo "    or falling back to system python3 for standalone setup..."
  SIRIL_PY="$(command -v python3)"
fi

echo "Using Python: ${SIRIL_PY}"

# 1. Install native ARM64 Apple Silicon dependencies (PyTorch Metal MPS + ONNX CoreML + PyQt6 + Astro)
echo "[1/4] Installing ARM64 Apple Silicon dependencies (PyTorch MPS + CoreML + PyQt6)..."
"${SIRIL_PY}" -m pip install --upgrade pip
"${SIRIL_PY}" -m pip install numpy scipy astropy PyQt6 onnxruntime torch

# Link repository package into Siril's site-packages so `rc_astro_siril` resolves everywhere
SITE_PKGS="$("${SIRIL_PY}" -c 'import site; print(site.getsitepackages()[0])')"
echo "${REPO_DIR}" > "${SITE_PKGS}/sc_astra.pth"
echo "Linked ${SITE_PKGS}/sc_astra.pth -> ${REPO_DIR}"

# 2. Download pre-trained v4 weights from GitHub Releases if not present locally
if [[ ! -f "${REPO_DIR}/models/blurx_nb_v1.pt" ]] || [[ ! -f "${REPO_DIR}/models/noisex_nb_v1.pt" ]] || [[ ! -f "${REPO_DIR}/models/starx_nb_v1.pt" ]]; then
  echo "[2/4] Downloading SC_Astra v4 pre-trained weights from GitHub Releases..."
  "${SIRIL_PY}" "${REPO_DIR}/download_weights.py"
else
  echo "[2/4] Pre-trained SC_Astra v4 weights already present in models/."
fi

# 3. Probe Metal MPS / CoreML acceleration
echo "[3/4] Verifying Apple Silicon Metal MPS / CoreML Neural Engine acceleration..."
"${SIRIL_PY}" -c "
import sys
sys.path.insert(0, '${REPO_DIR}')
from rc_astro_siril.processors import get_device_info
print('  Active Accelerator:', get_device_info(use_gpu=True))
"

# 4. Register plugins into macOS Siril 1.4 config.1.4.ini
echo "[4/4] Registering SC_Astra plugins into Siril 1.4 Scripts menu..."
"${SIRIL_PY}" "${REPO_DIR}/install_to_siril.py"

echo "======================================================================"
echo "  Done! Open Siril.app -> Scripts -> RC_Astro_Narrowband_Suite        "
echo "  Or launch standalone UI:                                            "
echo "    ${SIRIL_PY} ${REPO_DIR}/siril_plugins/RC_Astro_Narrowband_Suite.py --gui"
echo "======================================================================"
