"""Local, validated receiver preferences. Demo mode is never persisted."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Tuple


DEFAULT_PATH = Path(__file__).resolve().parent.parent / "signal_discover.local.json"
DEFAULTS = {
    "tools_dir": "", "serial": "", "start_mhz": 1, "end_mhz": 6000,
    "bin_khz": 100, "sweeps": 3, "threshold_db": 10, "min_hits": 1,
    "lna_gain": 16, "vga_gain": 20, "sample_rate": 8, "duration_s": .25,
}
_RANGES = {
    "start_mhz": (1, 5999), "end_mhz": (2, 6000), "bin_khz": (2.445, 5000),
    "sweeps": (1, 100), "threshold_db": (3, 60), "min_hits": (1, 100),
    "lna_gain": (0, 40), "vga_gain": (0, 62), "sample_rate": (8, 20),
    "duration_s": (.05, 2),
}
_INTEGER_KEYS = {"start_mhz", "end_mhz", "sweeps", "min_hits", "lna_gain", "vga_gain"}


def _parse_value(key, value):
    if key in ("tools_dir", "serial"):
        if not isinstance(value, str) or "\x00" in value or len(value) > 4096:
            raise ValueError
        parsed = value.strip()
        if key == "serial" and parsed and not re.fullmatch(r"[0-9a-fA-F]{1,32}", parsed):
            raise ValueError
        return parsed
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError
    parsed = float(value)
    low, high = _RANGES[key]
    if not math.isfinite(parsed) or not low <= parsed <= high:
        raise ValueError
    if key in _INTEGER_KEYS and not parsed.is_integer():
        raise ValueError
    if (key == "lna_gain" and parsed % 8) or (key == "vga_gain" and parsed % 2):
        raise ValueError
    if key == "sample_rate" and parsed not in (8, 10, 12.5, 16, 20):
        raise ValueError
    return int(parsed) if parsed.is_integer() else parsed


def equivalent_setting(key, left, right) -> bool:
    """Compare UI strings and stored numeric values without treating formatting as an edit."""
    try:
        return _parse_value(key, left) == _parse_value(key, right)
    except (ValueError, TypeError, OverflowError, KeyError):
        return False


def _validated(values: Dict[str, Any]) -> Tuple[Dict[str, Any], list]:
    result = DEFAULTS.copy()
    invalid = []
    for key, value in values.items():
        if key not in DEFAULTS:
            continue
        try:
            result[key] = _parse_value(key, value)
        except (ValueError, TypeError, OverflowError):
            invalid.append(key)
    if result["start_mhz"] >= result["end_mhz"]:
        invalid.extend(["start_mhz", "end_mhz"])
        result["start_mhz"], result["end_mhz"] = 1, 6000
    if result["min_hits"] > result["sweeps"]:
        invalid.append("min_hits")
        result["min_hits"] = 1
    return result, sorted(set(invalid))


def load_settings(path=None) -> Tuple[Dict[str, Any], str]:
    """Return complete preferences and a nonfatal diagnostic, if necessary."""
    target = Path(path) if path is not None else DEFAULT_PATH
    try:
        with target.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("È richiesto un oggetto JSON.")
    except FileNotFoundError:
        return DEFAULTS.copy(), ""
    except (OSError, ValueError, UnicodeError) as exc:
        return DEFAULTS.copy(), f"Configurazione locale non leggibile; usati i valori predefiniti. {exc}"
    values, invalid = _validated(data)
    warning = ("Impostazioni locali non valide ripristinate: " + ", ".join(invalid)) if invalid else ""
    return values, warning


def patch_settings(values, baseline, path=None, keys=None, force_keys=()):
    """Merge this window's edits into the latest file instead of writing a stale snapshot.

    Excluded fields and fields unchanged since this window loaded its baseline
    retain the values most recently saved by another window or external setup.
    """
    latest, _ = load_settings(path)
    selected = set(values) if keys is None else set(keys)
    forced = set(force_keys)
    for key in selected:
        if key not in DEFAULTS or key not in values:
            continue
        if key in forced or not equivalent_setting(key, values[key], baseline.get(key, DEFAULTS[key])):
            latest[key] = values[key]
    normalized, invalid = _validated(latest)
    if invalid:
        raise ValueError("Impostazioni non valide: " + ", ".join(invalid))
    save_settings(normalized, path)
    return normalized


def save_settings(values: Dict[str, Any], path=None) -> None:
    """Atomically write known keys only; reject invalid values before writing."""
    normalized, invalid = _validated(values)
    if invalid:
        raise ValueError("Impostazioni non valide: " + ", ".join(invalid))
    target = Path(path) if path is not None else DEFAULT_PATH
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=target.parent, prefix=".signal_discover_",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(normalized, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
