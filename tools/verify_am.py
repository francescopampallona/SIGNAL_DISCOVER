"""Receive-only AM preset check; no audio playback or preference changes."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_discover.discovery import discover
from signal_discover.models import CaptureConfig, ScanConfig
from signal_discover.reports import export_csv
from signal_discover.scan_bands import BANDS
from signal_discover.settings import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", choices=("mw", "49m", "31m"), default="mw")
    parser.add_argument("--lna", type=int)
    parser.add_argument("--vga", type=int)
    args = parser.parse_args()
    hint = {"mw": "onde medie", "49m": "49 m", "31m": "31 m"}[args.band]
    band = next(band for band in BANDS if hint in band.name)
    settings, warning = load_settings()
    if warning:
        raise RuntimeError(warning)
    config = ScanConfig(start_mhz=band.start_mhz, end_mhz=band.end_mhz,
                        bin_width_hz=int(band.bin_khz * 1000), sweeps=settings["sweeps"],
                        threshold_db=settings["threshold_db"], min_hits=settings["min_hits"],
                        lna_gain=settings["lna_gain"] if args.lna is None else args.lna,
                        vga_gain=settings["vga_gain"] if args.vga is None else args.vga,
                        tools_dir=settings["tools_dir"], serial=settings["serial"])
    config.validate()
    template = CaptureConfig(band.start_mhz * 1e6, sample_rate=int(settings["sample_rate"] * 1e6),
                             duration_s=settings["duration_s"])
    stop = threading.Event()
    timer = threading.Timer(120, stop.set)
    timer.start()
    try:
        result = discover(config, template, stop, lambda event: print(event.message, flush=True))
    finally:
        timer.cancel()
    report = dict(source="hackrf", recorded_at=datetime.now(timezone.utc).isoformat(),
                  profile=band.name, start_mhz=config.start_mhz, end_mhz=config.end_mhz,
                  bin_width_hz=config.bin_width_hz, lna=config.lna_gain, vga=config.vga_gain,
                  threshold_db=config.threshold_db, min_hits=config.min_hits,
                  sweeps=result.scan.completed_sweeps, bins=len(result.scan.frequencies_hz),
                  candidates=result.total_candidates, analyzed=result.attempted,
                  rejected=result.rejected, cancelled=result.cancelled, error=result.error,
                  first_bin_hz=float(result.scan.frequencies_hz[0]) if len(result.scan.frequencies_hz) else None,
                  last_bin_hz=float(result.scan.frequencies_hz[-1]) if len(result.scan.frequencies_hz) else None,
                  signals=[dict(frequency_hz=record.analysis.frequency_hz, family=record.modulation_family,
                                modulation=record.analysis.modulation, snr_db=record.analysis.snr_db)
                           for record in result.signals])
    destination = ROOT / "verification"
    destination.mkdir(exist_ok=True)
    stem = f"am_{args.band}_{config.lna_gain}_{config.vga_gain}"
    (destination / (stem + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    export_csv(str(destination / (stem + ".csv")), result)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if result.error or result.cancelled:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
