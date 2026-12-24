#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SC Astro Pre-Trained Weights Downloader
=======================================
Downloads optional BlurX & legacy v4 `.pt` (PyTorch CUDA / Apple Metal MPS) and/or
`.onnx` (ONNX Runtime CoreML / DirectML / CPU) weights from GitHub Releases into `models/`.

Note: The latest linear FieldNet (StarX / RGB NoiseX) and NarrowbandNet (Ha/OIII/SII
weak-signal NoiseX) weights are already bundled directly inside `sc_astro_siril/weights/`!

Usage:
  python download_weights.py               # Download all optional .pt + .onnx files
  python download_weights.py --format pt   # PyTorch weights only
  python download_weights.py --format onnx # ONNX weights only
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

DEFAULT_REPO = "Distagon-T/SC_Astra"
DEFAULT_TAG = "v4.0.0"

WEIGHT_FILES: Dict[str, List[str]] = {
    "pt": [
        "blurx_nb_v1.pt",
        "noisex_nb_v1.pt",
        "starx_nb_v1.pt",
        "starx_nb_v2.pt",
        "starx_rgb_v2.pt",
    ],
    "onnx": [
        "blurx_nb_v1.onnx",
        "noisex_nb_v1.onnx",
        "starx_nb_v1.onnx",
        "starx_nb_v2.onnx",
        "starx_rgb_v2.onnx",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_asset(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def _reporthook(blocks: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            done = min(blocks * block_size, total_size)
            pct = 100.0 * done / total_size
            mb_done = done / (1024 * 1024)
            mb_tot = total_size / (1024 * 1024)
            sys.stdout.write(f"\r  -> {dest.name}: {mb_done:5.1f} / {mb_tot:5.1f} MB ({pct:5.1f}%)")
            sys.stdout.flush()

    req_url = url
    urllib.request.urlretrieve(req_url, tmp, reporthook=_reporthook)
    sys.stdout.write("\n")
    tmp.replace(dest)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download SC Astro pre-trained neural weights.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository (owner/name)")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="GitHub Release tag")
    parser.add_argument(
        "--format",
        choices=("all", "pt", "onnx"),
        default="all",
        help="Weight format to download (default: all)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
        help="Destination directory for weights",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = parser.parse_args(argv)

    targets: List[str] = []
    if args.format in ("all", "pt"):
        targets.extend(WEIGHT_FILES["pt"])
    if args.format in ("all", "onnx"):
        targets.extend(WEIGHT_FILES["onnx"])

    print(f"[SC Astro] Downloading {len(targets)} weight files from https://github.com/{args.repo}/releases/tag/{args.tag}")
    for fname in targets:
        dest = args.models_dir / fname
        if dest.is_file() and dest.stat().st_size > 1_000_000 and not args.force:
            print(f"  [SKIP] {dest.name} already exists ({dest.stat().st_size / 1048576:.1f} MB)")
            continue
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{fname}"
        try:
            download_asset(url, dest)
            print(f"  [OK]   {dest.name} (SHA-256: {sha256_file(dest)[:16]}...)")
        except Exception as exc:
            print(f"  [ERR]  Failed to download {url}: {exc}", file=sys.stderr)
            return 1

    print("[SC Astro] All requested model weights are ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
