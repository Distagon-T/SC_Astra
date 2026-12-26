#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
install_to_siril.py — Safe Siril 1.4.x Plugin Installer for SC Astro Studio
===========================================================================
Safely registers `SC_Astro_plugins/` (containing the single unified `SC_Astro_Studio.py`
workstation entry point) into Siril 1.4's GLib GKeyFile configuration (`config.1.4.ini`)
under `[gui]` `script_path`, while:
  1. Creating a `.bak` backup of `config.1.4.ini` first,
  2. Preserving Siril's built-in stock `.ssf` and user script folders,
  3. Formatting GLib `GKeyFile` `STRLIST` entries cleanly across Windows, macOS & Linux,
  4. Preserving every other line in `config.1.4.ini` byte-for-byte.
"""

from __future__ import annotations

import os
import sys
import shutil
import argparse
import py_compile
from pathlib import Path
from typing import List, Tuple

sys.dont_write_bytecode = True

EXPECTED_PLUGINS = (
    "SC_Astro_Studio.py",
)


def default_siril_config_path() -> Path:
    home = Path.home()
    if sys.platform == "darwin":
        mac_candidates = [
            home / "Library/Application Support/org.siril.Siril/siril/config.1.4.ini",
            home / "Library/Application Support/org.free-astro.Siril/siril/config.1.4.ini",
            home / "Library/Application Support/org.siril.Siril/config.1.4.ini",
            home / "Library/Application Support/siril/config.1.4.ini",
            home / ".config/siril/config.1.4.ini",
        ]
        for c in mac_candidates:
            if c.is_file():
                return c
        return mac_candidates[0]
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(home / "AppData/Local")
        return Path(local_app) / "siril" / "config.1.4.ini"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME") or str(home / ".config")
    return Path(xdg_cfg) / "siril" / "config.1.4.ini"


def default_builtin_script_dirs() -> List[str]:
    """
    When Siril's `gui.script_path` is initially empty in `config.1.4.ini`, Siril falls
    back to its built-in default directories. Including any existing built-in script
    directories when populating `script_path` ensures Siril's stock `.ssf` preprocessing
    scripts remain visible alongside our new Python plugins across Windows, macOS, and Linux.
    """
    home = Path.home()
    if sys.platform == "darwin":
        candidates = [
            Path("/Applications/Siril.app/Contents/Resources/share/siril/scripts"),
            home / "Library/Application Support/org.siril.Siril/siril/scripts",
            home / "Library/Application Support/org.free-astro.Siril/siril/scripts",
            home / "Library/Application Support/org.siril.Siril/scripts",
            home / "Library/Application Support/siril/scripts",
            home / ".siril/scripts",
        ]
    elif sys.platform == "win32":
        candidates = [
            Path(r"C:\Program Files\Siril\scripts"),
            Path(os.environ.get("APPDATA", str(home / "AppData/Roaming"))) / "siril" / "scripts",
            Path(os.environ.get("LOCALAPPDATA", str(home / "AppData/Local"))) / "siril" / "scripts",
        ]
    else:
        candidates = [
            Path("/usr/share/siril/scripts"),
            Path("/usr/local/share/siril/scripts"),
            home / ".local/share/siril/scripts",
            home / ".siril/scripts",
        ]
    return [str(p) for p in candidates if p.is_dir()]


def parse_glib_strlist(raw_val: str) -> List[str]:
    """Parses a GLib GKeyFile semicolon-delimited string list (`item1;item2;`)."""
    val = raw_val.strip()
    if not val:
        return []
    items: List[str] = []
    for part in val.split(";"):
        p = part.strip()
        if not p:
            continue
        # Unescape GLib GKeyFile double-backslashes
        unescaped = p.replace("\\\\", "\\")
        items.append(os.path.normpath(unescaped))
    return items


def format_glib_strlist(paths: List[str]) -> str:
    """Formats a list of Windows/POSIX paths as a GLib GKeyFile STRLIST (`p1;p2;`)."""
    if not paths:
        return ""
    escaped = [os.path.normpath(p).replace("\\", "\\\\") for p in paths]
    return ";".join(escaped) + ";"


def deduplicate_paths(paths: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for p in paths:
        norm = os.path.normcase(os.path.normpath(p))
        if norm not in seen:
            seen.add(norm)
            out.append(os.path.normpath(p))
    return out


def update_siril_ini_content(
    raw_text: str,
    plugin_dir: Path,
    remove: bool = False,
    legacy_remove_dirs: Tuple[Path, ...] = (),
) -> Tuple[str, List[str], bool]:
    """
    Surgically updates ONLY `script_path=...` inside `[gui]` in `config.1.4.ini`,
    preserving line endings and every other line byte-for-byte.
    """
    newline = "\r\n" if "\r\n" in raw_text else "\n"
    lines = raw_text.splitlines(keepends=True)

    in_gui = False
    gui_header_idx = -1
    script_path_idx = -1
    current_raw_val = ""

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_gui and script_path_idx == -1:
                # Reached next section after [gui] without finding script_path=
                pass
            in_gui = stripped.lower() == "[gui]"
            if in_gui:
                gui_header_idx = idx
            continue

        if in_gui and not stripped.startswith(("#", ";")) and "=" in stripped:
            k, v = line.split("=", 1)
            if k.strip() == "script_path":
                script_path_idx = idx
                current_raw_val = v.strip()
                break

    existing_paths = parse_glib_strlist(current_raw_val)
    target_norm = os.path.normcase(os.path.normpath(str(plugin_dir)))
    legacy_norms = {
        os.path.normcase(os.path.normpath(str(lp)))
        for lp in legacy_remove_dirs
        if os.path.normcase(os.path.normpath(str(lp))) != target_norm
    }

    if remove:
        remove_set = {target_norm} | legacy_norms
        new_paths = [
            p for p in existing_paths if os.path.normcase(os.path.normpath(p)) not in remove_set
        ]
    else:
        seed_paths = [
            p for p in existing_paths if os.path.normcase(os.path.normpath(p)) not in legacy_norms
        ]
        if not seed_paths:
            seed_paths.extend(default_builtin_script_dirs())
        seed_paths.append(str(plugin_dir))
        new_paths = deduplicate_paths(seed_paths)

    formatted_val = format_glib_strlist(new_paths)
    new_line_body = f"script_path={formatted_val}"

    changed = False
    if script_path_idx >= 0:
        old_line = lines[script_path_idx]
        line_ending = "\r\n" if old_line.endswith("\r\n") else ("\n" if old_line.endswith("\n") else newline)
        replacement = new_line_body + line_ending
        if old_line != replacement:
            lines[script_path_idx] = replacement
            changed = True
    elif gui_header_idx >= 0:
        lines.insert(gui_header_idx + 1, new_line_body + newline)
        changed = True
    else:
        if lines and not lines[-1].endswith(("\n", "\r\n")):
            lines[-1] = lines[-1] + newline
        lines.append(f"{newline}[gui]{newline}{new_line_body}{newline}")
        changed = True

    return "".join(lines), new_paths, changed


def verify_plugins(plugin_dir: Path) -> List[Path]:
    if not plugin_dir.is_dir():
        raise FileNotFoundError(f"Plugin directory not found: {plugin_dir}")

    verified: List[Path] = []
    # Redirect temp bytecode check to E:\myAstraAddon\.tmp so zero bytes touch C:
    tmp_dir = plugin_dir.parent / ".tmp" / "py_compile_check"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for name in EXPECTED_PLUGINS:
        fp = plugin_dir / name
        if not fp.is_file():
            raise FileNotFoundError(f"Missing expected Siril plugin script: {fp}")
        cfile = tmp_dir / (name + "c")
        py_compile.compile(str(fp), cfile=str(cfile), doraise=True)
        try:
            cfile.unlink(missing_ok=True)
        except Exception:
            pass
        verified.append(fp)
    return verified


def main(argv: List[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent
    default_plugins = repo_root / "SC_Astro_plugins"
    legacy_plugins = (repo_root / "siril_plugins",)

    parser = argparse.ArgumentParser(
        description="Register SC Astro Studio plugin into Siril 1.4 config.1.4.ini"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_siril_config_path(),
        help="Path to Siril 1.4.6 config.1.4.ini",
    )
    parser.add_argument(
        "--plugin-dir",
        type=Path,
        default=default_plugins,
        help="Path to SC_Astro_plugins directory",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove SC_Astro_plugins from Siril config.1.4.ini script_path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying config.1.4.ini",
    )
    args = parser.parse_args(argv)

    plugin_dir = args.plugin_dir.resolve()
    config_path = args.config

    print(f"[SC Astro Installer] Verifying plugin scripts in: {plugin_dir}")
    verified = verify_plugins(plugin_dir)
    for vf in verified:
        print(f"  [OK] {vf.name} (syntax & AST verified)")

    if not config_path.is_file():
        print(f"[SC Astro Installer] Error: Siril config file not found at {config_path}", file=sys.stderr)
        return 1

    raw_bytes = config_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8")

    new_text, final_paths, changed = update_siril_ini_content(
        raw_text,
        plugin_dir=plugin_dir,
        remove=args.uninstall,
        legacy_remove_dirs=legacy_plugins,
    )

    if args.dry_run:
        print(f"[SC Astro Installer] Dry run (changed={changed}). Resulting gui.script_path:")
        for p in final_paths:
            print(f"  - {p}")
        return 0

    bak_path = config_path.with_name(config_path.name + ".bak")
    if not bak_path.exists():
        shutil.copy2(config_path, bak_path)
        print(f"[SC Astro Installer] Created backup: {bak_path}")
    else:
        print(f"[SC Astro Installer] Existing original backup preserved: {bak_path}")

    if changed:
        config_path.write_bytes(new_text.encode("utf-8"))
        action = "Removed from" if args.uninstall else "Registered into"
        print(f"[SC Astro Installer] {action} {config_path}:")
    else:
        print(f"[SC Astro Installer] Already up-to-date in {config_path}:")

    for p in final_paths:
        print(f"  - {p}")

    print("\n[SC Astro Installer] Ready! Open Siril 1.4 -> Scripts Menu to launch:")
    for vf in verified:
        print(f"  * {vf.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
