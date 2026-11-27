"""End-to-end receive-only check using exactly the application's backend."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_discover.analysis import analyze
from signal_discover.backend import capture, check_device, scan
from signal_discover.models import CaptureConfig, ScanConfig
from signal_discover.reports import export_analysis, export_csv
from signal_discover.settings import load_settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--band", choices=("fm", "full"), default="fm")
    args = parser.parse_args()
    settings, warning = load_settings()
    if warning:
        raise RuntimeError(warning)
    output = ROOT / "verification"
    output.mkdir(exist_ok=True)
    started = time.monotonic()
    device = check_device(settings["tools_dir"], settings["serial"])
    print(device, flush=True)
    config = ScanConfig(
        start_mhz=88 if args.band == "fm" else 1,
        end_mhz=108 if args.band == "fm" else 6000,
        bin_width_hz=25_000 if args.band == "fm" else 100_000,
        sweeps=3, threshold_db=settings["threshold_db"], min_hits=settings["min_hits"],
        lna_gain=settings["lna_gain"], vga_gain=settings["vga_gain"],
        tools_dir=settings["tools_dir"], serial=settings["serial"], demo=False,
    )
    stop = threading.Event()
    last_print = 0.

    def update(event):
        nonlocal last_print
        if event.result is not None or time.monotonic() - last_print >= 3:
            print(event.message, flush=True)
            last_print = time.monotonic()

    result = scan(config, stop, update)
    export_csv(str(output / (args.band + "_frequenze.csv")), result)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(), "source": "hackrf",
        "device_info": device, "requested_start_mhz": config.start_mhz,
        "requested_end_mhz": config.end_mhz, "requested_bin_width_hz": config.bin_width_hz,
        "threshold_db": config.threshold_db, "minimum_hits": config.min_hits,
        "completed_sweeps": result.completed_sweeps,
        "bins": len(result.frequencies_hz), "detected_signals": len(result.signals),
        "first_bin_hz": float(result.frequencies_hz[0]),
        "last_bin_hz": float(result.frequencies_hz[-1]),
        "sweep_elapsed_s": round(time.monotonic() - started, 3),
    }
    if args.band == "fm" and result.signals:
        candidate = max(result.signals, key=lambda value: value.snr_db)
        capture_config = CaptureConfig(
            frequency_hz=candidate.frequency_hz, bandwidth_hint_hz=candidate.bandwidth_hz,
            tools_dir=settings["tools_dir"], serial=settings["serial"],
            lna_gain=settings["lna_gain"], vga_gain=settings["vga_gain"], demo=False,
        )
        print(f"Acquisizione IQ reale a {candidate.frequency_hz / 1e6:.6f} MHz", flush=True)
        iq = capture(capture_config, stop)
        analysis = analyze(iq, candidate.bandwidth_hz)
        export_analysis(str(output / "fm_analisi.json"), analysis, False, config, capture_config)
        report["capture"] = {"frequency_hz": analysis.frequency_hz,
                              "iq_samples": len(iq.samples), "sample_rate": iq.sample_rate,
                              "modulation": analysis.modulation, "confidence": analysis.confidence,
                              "snr_db": analysis.snr_db, "encryption": analysis.encryption_status}
    (output / (args.band + "_verifica.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
