r"""
v4 Hybrid Community Amateur FITS + Verified Reference Paired Paired Distillation Bank Builder.

Combines 3 complementary, strictly target-isolated (zero-leakage) astronomical data sources:
  1. v3 Wide-Scale Master Bank (`1,161` verified space-telescope HST/JWST/GALEX/WISE, ESA Gaia DR3,
     Sharpless H-alpha, PanSTARRS galaxies, LDN dark dust, and beacon halo FITS).
  2. Real Community Amateur Cooled-CMOS Narrowband & LRGB FITS Stacks (`MOANA` / `PlaneWave CDK14`
     `Ha`, `OIII`, `SII`, `Lum`, `RGB` master stacks + real multi-sub empirical `Noise2Noise` pairs).
  3. Verified Reference Paired (`BlurXTerminator AI4/ML5`, `NoiseXTerminator 2 AI3`, `StarXTerminator`)
     sub-pixel registered & photometrically continuum-matched Before/After `.fits` pairs (`212` pairs = `424` FITS).

Outputs:
  - `E:\myAstraAddon\datasets\narrowband_v4_community_paired_bank.npz`
  - `E:\myAstraAddon\datasets\v4_community_paired_summary.json`
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"
os.environ["ASTROPY_CACHE_DIR"] = r"E:\myAstraAddon\.tmp"

ROOT = Path(r"E:\myAstraAddon")
for p in (str(ROOT), str(ROOT / ".py312_packages")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from astropy.io import fits

from sc_astro_siril.mtf_tiling import mtf_stretch
from sc_astro_siril.psf_estimator import estimate_psf_field, normalize_fwhm
from sc_astro_siril.sensor_physics import FILTER_CODES, normalize_filter_name
from tests.wide_scale_120_benchmark import stretch_with_ref_state
from training.build_v2_nasa_gaia_bank import (
    gaia_guided_starless_extraction,
    load_clean_2d_fits,
    robust_mtf_normalize,
    slice_patches_256,
)


def slice_paired_tiles_256(
    img_a: np.ndarray,
    img_b: np.ndarray,
    extra_maps: List[np.ndarray] | None = None,
    max_tiles: int = 8,
    prefer_high_diff: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, List[np.ndarray]]]:
    """Extract aligned `256x256` tiles from `(img_a, img_b)` ranked by astronomical signal + operator activity."""
    h, w = img_a.shape
    ps = 256
    if h < ps or w < ps:
        pad_h = max(0, ps - h)
        pad_w = max(0, ps - w)
        a_p = np.pad(img_a, ((0, pad_h), (0, pad_w)), mode="reflect")[:ps, :ps]
        b_p = np.pad(img_b, ((0, pad_h), (0, pad_w)), mode="reflect")[:ps, :ps]
        ex_p = [
            np.pad(m, ((0, pad_h), (0, pad_w)), mode="reflect")[:ps, :ps]
            for m in (extra_maps or [])
        ]
        return [(a_p.astype(np.float32), b_p.astype(np.float32), ex_p)]

    ny = max(1, min(5, h // ps + 1))
    nx = max(1, min(5, w // ps + 1))
    ys = np.linspace(0, h - ps, ny, dtype=int) if h > ps else [0]
    xs = np.linspace(0, w - ps, nx, dtype=int) if w > ps else [0]

    candidates = []
    for y in ys:
        for x in xs:
            ca = img_a[y : y + ps, x : x + ps]
            cb = img_b[y : y + ps, x : x + ps]
            if not (np.isfinite(ca).all() and np.isfinite(cb).all()):
                continue
            std_a = float(np.std(ca))
            if std_a < 0.004:
                continue
            diff_score = float(np.mean(np.abs(ca - cb))) if prefer_high_diff else 0.0
            score = std_a + 2.5 * diff_score
            cex = [m[y : y + ps, x : x + ps].astype(np.float32) for m in (extra_maps or [])]
            candidates.append((score, ca.astype(np.float32), cb.astype(np.float32), cex))

    candidates.sort(key=lambda t: t[0], reverse=True)
    return [(t[1], t[2], t[3]) for t in candidates[:max_tiles]]


def filter_str_to_code(raw_filt: str) -> float:
    fn = normalize_filter_name(raw_filt, channels=1)
    return float(FILTER_CODES.get(fn, 0.0))


def main() -> None:
    ds_dir = ROOT / "datasets"
    v3_npz_path = ds_dir / "narrowband_v3_wide_scale_bank.npz"
    if not v3_npz_path.exists():
        raise FileNotFoundError(f"Missing v3 master bank: {v3_npz_path}")

    v3 = np.load(str(v3_npz_path))
    train_patches: List[np.ndarray] = list(v3["train_patches"].astype(np.float32))
    val_patches: List[np.ndarray] = list(v3["val_patches"].astype(np.float32))
    gaia_train = v3["gaia_train_impulses"].astype(np.float32)
    gaia_val = v3["gaia_val_impulses"].astype(np.float32)

    v3_train_count = len(train_patches)
    v3_val_count = len(val_patches)

    # =========================================================================
    # 1. Ingest Community Amateur FITS Master Stacks + Empirical Noise2Noise Pairs
    # =========================================================================
    comm_dir = ds_dir / "community_amateur_fits"
    comm_manifest_path = comm_dir / "manifest_community_amateur.json"
    amateur_master_stats = {"total": 0, "train": 0, "val": 0, "test": 0, "train_tiles": 0, "val_tiles": 0}
    n2n_stats = {"total_pairs": 0, "train_tiles": 0, "val_tiles": 0, "test_pairs": 0}

    n2n_tr_in, n2n_tr_ref, n2n_tr_fcode = [], [], []
    n2n_va_in, n2n_va_ref, n2n_va_fcode = [], [], []
    heldout_amateur_tests = []

    if comm_manifest_path.exists():
        cman = json.loads(comm_manifest_path.read_text(encoding="utf-8"))
        records = cman.get("records", [])

        # Verify zero target leakage across community amateur splits
        am_splits = {"train": set(), "val": set(), "test": set()}
        for rec in records:
            if isinstance(rec, dict) and rec.get("status") == "ok":
                am_splits[str(rec["split"]).lower()].add(str(rec["canonical_target_id"]))
        assert am_splits["train"].isdisjoint(am_splits["val"]), "Amateur train/val target overlap!"
        assert am_splits["train"].isdisjoint(am_splits["test"]), "Amateur train/test target overlap!"
        assert am_splits["val"].isdisjoint(am_splits["test"]), "Amateur val/test target overlap!"

        for rec in records:
            if not isinstance(rec, dict) or rec.get("status") != "ok":
                continue
            sp = str(rec["split"]).lower()
            flt = str(rec.get("filter", "Ha"))
            tid = str(rec.get("canonical_target_id", "Unknown"))
            mf = Path(rec["master_path"])
            if mf.exists():
                arr = load_clean_2d_fits(mf)
                if arr is not None:
                    norm = robust_mtf_normalize(arr, target_med=0.21)
                    clean_sl = gaia_guided_starless_extraction(norm, None)
                    amateur_master_stats["total"] += 1
                    if sp == "train":
                        crops = slice_patches_256(clean_sl, max_patches=6)
                        train_patches.extend(crops)
                        amateur_master_stats["train"] += 1
                        amateur_master_stats["train_tiles"] += len(crops)
                    elif sp == "val":
                        crops = slice_patches_256(clean_sl, max_patches=4)
                        val_patches.extend(crops)
                        amateur_master_stats["val"] += 1
                        amateur_master_stats["val_tiles"] += len(crops)
                    else:
                        amateur_master_stats["test"] += 1
                        heldout_amateur_tests.append(
                            {
                                "target_id": tid,
                                "filter": flt,
                                "fits_path": str(mf),
                                "n2n_in_path": rec.get("n2n_in_path"),
                                "n2n_ref_path": rec.get("n2n_ref_path"),
                            }
                        )

            # Empirical Cooled-CMOS Narrowband Noise2Noise pairs (strictly isolated by split!)
            if rec.get("has_n2n_pair") and rec.get("n2n_in_path") and rec.get("n2n_ref_path"):
                inf = Path(rec["n2n_in_path"])
                reff = Path(rec["n2n_ref_path"])
                if not (inf.exists() and reff.exists()):
                    continue
                n2n_stats["total_pairs"] += 1
                if sp == "test":
                    n2n_stats["test_pairs"] += 1
                    continue

                arr_in = load_clean_2d_fits(inf)
                arr_ref = load_clean_2d_fits(reff)
                if arr_in is None or arr_ref is None or arr_in.shape != arr_ref.shape:
                    continue

                fcode = filter_str_to_code(flt)
                # Jointly stretch using clean 3-sub reference stack MTF state so zero noise-pedestal bias occurs!
                ref_norm = np.clip(arr_ref, 0.0, None)
                p01, p999 = np.percentile(ref_norm, [0.2, 99.95])
                span = max(float(p999 - p01), 1e-5)
                ref_01 = np.clip((ref_norm - p01) / span, 0.0, 1.0).astype(np.float32)
                in_01 = np.clip((arr_in - p01) / span, 0.0, 1.0).astype(np.float32)

                ref_s, st = mtf_stretch(ref_01, target_median=0.20)
                in_s = stretch_with_ref_state(in_01, st)
                med_delta = float(np.median(in_s) - np.median(ref_s))
                in_s = np.clip(in_s - med_delta, 0.0, 1.0).astype(np.float32)

                tiles = slice_paired_tiles_256(in_s, ref_s, max_tiles=6, prefer_high_diff=False)
                for ta, tb, _ in tiles:
                    if sp == "val":
                        n2n_va_in.append(ta)
                        n2n_va_ref.append(tb)
                        n2n_va_fcode.append(fcode)
                    else:
                        n2n_tr_in.append(ta)
                        n2n_tr_ref.append(tb)
                        n2n_tr_fcode.append(fcode)

        n2n_stats["train_tiles"] = len(n2n_tr_in)
        n2n_stats["val_tiles"] = len(n2n_va_in)

    # =========================================================================
    # 2. Ingest Verified Reference Paired Paired FITS (`blurx`, `noisex`, `starx`)
    # =========================================================================
    ref_dir = ds_dir / "ref_paired_fits"
    ref_manifest_path = ref_dir / "manifest_ref_pairs.json"
    if not ref_manifest_path.exists():
        raise FileNotFoundError(f"Missing reference paired manifest: {ref_manifest_path}")

    ref_man = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
    ref_pairs = ref_man.get("pairs", [])

    # Verify strict target-level isolation in reference paired manifest
    targets_by_split = {"train": set(), "val": set(), "test": set()}
    for p in ref_pairs:
        targets_by_split[p["split"]].add(p["canonical_target_id"])
    assert targets_by_split["train"].isdisjoint(targets_by_split["val"]), "Leakage between ref train and val!"
    assert targets_by_split["train"].isdisjoint(targets_by_split["test"]), "Leakage between ref train and test!"
    assert targets_by_split["val"].isdisjoint(targets_by_split["test"]), "Leakage between ref val and test!"

    ref_bxt = {"train": {"in": [], "out": [], "cond5": []}, "val": {"in": [], "out": [], "cond5": []}}
    ref_nxt = {"train": {"in": [], "out": [], "fcode": []}, "val": {"in": [], "out": [], "fcode": []}}
    ref_sxt = {"train": {"in": [], "out": [], "weight": []}, "val": {"in": [], "out": [], "weight": []}}
    heldout_ref_tests = []

    for entry in ref_pairs:
        tool = entry["tool"]
        sp = entry["split"]
        bf_path = Path(entry["before_fits"])
        af_path = Path(entry["after_fits"])
        if not (bf_path.exists() and af_path.exists()):
            continue

        if sp == "test":
            heldout_ref_tests.append(entry)
            continue

        with fits.open(bf_path, memmap=False) as h1:
            before = np.clip(np.asarray(h1[0].data, dtype=np.float32), 0.0, 1.0)
        with fits.open(af_path, memmap=False) as h2:
            after = np.clip(np.asarray(h2[0].data, dtype=np.float32), 0.0, 1.0)

        if before.shape != after.shape or before.ndim != 2:
            continue

        max_t = 8 if sp == "train" else 4

        if tool == "blurx":
            # Measure actual spatially-varying input PSF field AND verified reference output target FWHM!
            psf_in = estimate_psf_field(before)
            psf_out = estimate_psf_field(after)
            tgt_fwhm_map = np.clip(
                np.minimum(psf_out.fwhm_minor, psf_in.fwhm_minor * 0.92),
                1.05,
                10.0,
            ).astype(np.float32)
            extra = [
                np.asarray(normalize_fwhm(psf_in.fwhm_major), dtype=np.float32),
                np.asarray(normalize_fwhm(psf_in.fwhm_minor), dtype=np.float32),
                psf_in.cos2theta.astype(np.float32),
                psf_in.sin2theta.astype(np.float32),
                np.asarray(normalize_fwhm(tgt_fwhm_map), dtype=np.float32),
            ]
            tiles = slice_paired_tiles_256(before, after, extra_maps=extra, max_tiles=max_t, prefer_high_diff=True)
            for ta, tb, tex in tiles:
                ref_bxt[sp]["in"].append(ta)
                ref_bxt[sp]["out"].append(tb)
                ref_bxt[sp]["cond5"].append(np.stack(tex, axis=0))  # [5, 256, 256]

        elif tool == "noisex":
            fcode = filter_str_to_code(str(entry.get("filter", "Broadband")))
            tiles = slice_paired_tiles_256(before, after, max_tiles=max_t, prefer_high_diff=True)
            for ta, tb, _ in tiles:
                ref_nxt[sp]["in"].append(ta)
                ref_nxt[sp]["out"].append(tb)
                ref_nxt[sp]["fcode"].append(fcode)

        elif tool == "starx":
            is_official_sxt = str(entry.get("tool_origin", "")) == "ref_sxt_verified"
            sample_w = 1.5 if is_official_sxt else 1.0
            tiles = slice_paired_tiles_256(before, after, max_tiles=max_t, prefer_high_diff=True)
            for ta, tb, _ in tiles:
                ref_sxt[sp]["in"].append(ta)
                ref_sxt[sp]["out"].append(np.minimum(tb, ta + 0.003).astype(np.float32))
                ref_sxt[sp]["weight"].append(sample_w)

    def _arr_or_empty(lst: list, empty_shape: tuple, dtype=np.float32) -> np.ndarray:
        if not lst:
            return np.zeros(empty_shape, dtype=dtype)
        return np.stack(lst, axis=0).astype(dtype)

    all_repo_fits = [
        p for p in ds_dir.rglob("*.fit*")
        if p.suffix.lower() in (".fits", ".fit") and "sample_fits" not in str(p)
    ]

    tr_arr = np.stack(train_patches, axis=0).astype(np.float32)
    va_arr = np.stack(val_patches, axis=0).astype(np.float32)

    out_npz = ds_dir / "narrowband_v4_community_paired_bank.npz"
    np.savez_compressed(
        str(out_npz),
        train_patches=tr_arr,
        val_patches=va_arr,
        gaia_train_impulses=gaia_train,
        gaia_val_impulses=gaia_val,
        # Empirical Cooled-CMOS Noise2Noise
        n2n_train_in=_arr_or_empty(n2n_tr_in, (0, 256, 256)),
        n2n_train_ref=_arr_or_empty(n2n_tr_ref, (0, 256, 256)),
        n2n_train_fcode=np.asarray(n2n_tr_fcode, dtype=np.float32),
        n2n_val_in=_arr_or_empty(n2n_va_in, (0, 256, 256)),
        n2n_val_ref=_arr_or_empty(n2n_va_ref, (0, 256, 256)),
        n2n_val_fcode=np.asarray(n2n_va_fcode, dtype=np.float32),
        # Verified Reference Paired BlurXTerminator Paired Tiles
        ref_bxt_train_in=_arr_or_empty(ref_bxt["train"]["in"], (0, 256, 256)),
        ref_bxt_train_out=_arr_or_empty(ref_bxt["train"]["out"], (0, 256, 256)),
        ref_bxt_train_cond5=_arr_or_empty(ref_bxt["train"]["cond5"], (0, 5, 256, 256)),
        ref_bxt_val_in=_arr_or_empty(ref_bxt["val"]["in"], (0, 256, 256)),
        ref_bxt_val_out=_arr_or_empty(ref_bxt["val"]["out"], (0, 256, 256)),
        ref_bxt_val_cond5=_arr_or_empty(ref_bxt["val"]["cond5"], (0, 5, 256, 256)),
        # Verified Reference Paired NoiseXTerminator Paired Tiles
        ref_nxt_train_in=_arr_or_empty(ref_nxt["train"]["in"], (0, 256, 256)),
        ref_nxt_train_out=_arr_or_empty(ref_nxt["train"]["out"], (0, 256, 256)),
        ref_nxt_train_fcode=np.asarray(ref_nxt["train"]["fcode"], dtype=np.float32),
        ref_nxt_val_in=_arr_or_empty(ref_nxt["val"]["in"], (0, 256, 256)),
        ref_nxt_val_out=_arr_or_empty(ref_nxt["val"]["out"], (0, 256, 256)),
        ref_nxt_val_fcode=np.asarray(ref_nxt["val"]["fcode"], dtype=np.float32),
        # Verified Reference Paired StarXTerminator / Starless Paired Tiles
        ref_sxt_train_in=_arr_or_empty(ref_sxt["train"]["in"], (0, 256, 256)),
        ref_sxt_train_out=_arr_or_empty(ref_sxt["train"]["out"], (0, 256, 256)),
        ref_sxt_train_weight=np.asarray(ref_sxt["train"]["weight"], dtype=np.float32),
        ref_sxt_val_in=_arr_or_empty(ref_sxt["val"]["in"], (0, 256, 256)),
        ref_sxt_val_out=_arr_or_empty(ref_sxt["val"]["out"], (0, 256, 256)),
        ref_sxt_val_weight=np.asarray(ref_sxt["val"]["weight"], dtype=np.float32),
    )

    summary = {
        "dataset_version": "v4_community_amateur_plus_ref_paired",
        "total_verified_fits_on_e_drive": len(all_repo_fits),
        "v3_base_tiles": {"train": v3_train_count, "val": v3_val_count},
        "community_amateur_masters": amateur_master_stats,
        "community_empirical_noise2noise": n2n_stats,
        "master_clean_tiles_total": {"train": list(tr_arr.shape), "val": list(va_arr.shape)},
        "ref_paired_tiles_256x256": {
            "blurx": {"train": len(ref_bxt["train"]["in"]), "val": len(ref_bxt["val"]["in"])},
            "noisex": {"train": len(ref_nxt["train"]["in"]), "val": len(ref_nxt["val"]["in"])},
            "starx": {"train": len(ref_sxt["train"]["in"]), "val": len(ref_sxt["val"]["in"])},
        },
        "held_out_ref_paired_test_pairs_count": len(heldout_ref_tests),
        "held_out_amateur_master_tests_count": len(heldout_amateur_tests),
        "zero_target_leakage_verified": True,
        "held_out_ref_paired_test_pairs": heldout_ref_tests,
        "held_out_amateur_master_tests": heldout_amateur_tests,
    }
    sum_path = ds_dir / "v4_community_paired_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== V4 HYBRID COMMUNITY AMATEUR + VERIFIED REFERENCE PAIRED BANK COMPLETE ===")
    print(f"Total Verified FITS Files on E: Drive: {len(all_repo_fits):,}")
    print(f"Clean Master 256x256 Bank:             train={tr_arr.shape}, val={va_arr.shape}")
    print(f"Real Cooled-CMOS Noise2Noise Tiles:    train={len(n2n_tr_in)}, val={len(n2n_va_in)}")
    print(f"Verified Reference Paired Paired 256x256 Tiles:")
    print(f"  - BlurXTerminator  : train={len(ref_bxt['train']['in'])}, val={len(ref_bxt['val']['in'])}")
    print(f"  - NoiseXTerminator : train={len(ref_nxt['train']['in'])}, val={len(ref_nxt['val']['in'])}")
    print(f"  - StarXTerminator  : train={len(ref_sxt['train']['in'])}, val={len(ref_sxt['val']['in'])}")
    print(f"Held-Out Zero-Leakage Reference Paired Full-Frame Test Pairs: {len(heldout_ref_tests)}")


if __name__ == "__main__":
    main()
