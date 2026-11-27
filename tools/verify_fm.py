"""Receive-only automatic FM survey, optionally followed by bounded live listening."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from signal_discover import backend
from signal_discover.discovery import discover
from signal_discover.live_audio import run_live
from signal_discover.models import CaptureConfig, ScanConfig
from signal_discover.reports import export_csv
from signal_discover.settings import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-seconds", type=float, default=0.)
    parser.add_argument("--volume", type=float, default=.08)
    args = parser.parse_args()
    if not 0 <= args.listen_seconds <= 120 or not 0 <= args.volume <= 1:
        parser.error("Durata 0–120 secondi e volume 0–1.")
    settings, warning = load_settings()
    if warning:
        raise RuntimeError(warning)
    config = ScanConfig(98, 108, 25_000, 3, 10., 2, settings["lna_gain"], settings["vga_gain"],
                        settings["tools_dir"], settings["serial"])
    result = discover(config, CaptureConfig(100e6), threading.Event(),
                      lambda update: print(update.message, flush=True))
    out = ROOT / "verification"
    out.mkdir(exist_ok=True)
    export_csv(str(out / "fm_corrected_frequencies.csv"), result)
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), source="hackrf",
                   candidates=result.total_candidates, attempted=result.attempted,
                   classified=len(result.signals), error=result.error, signals=[])
    for record in result.signals:
        summary["signals"].append(dict(frequency_hz=record.analysis.frequency_hz,
            modulation=record.analysis.modulation, confidence=record.analysis.confidence,
            snr_db=record.analysis.snr_db, metrics=record.analysis.metrics,
            lna_gain=record.capture_config.lna_gain, vga_gain=record.capture_config.vga_gain))
    if args.listen_seconds:
        stations = [item for item in result.signals if item.modulation_family == "FM"]
        if not stations:
            raise RuntimeError("Nessuna FM riconosciuta per la prova live.")
        record = max(stations, key=lambda item: ("stereo" in item.analysis.modulation, item.analysis.snr_db))
        live_config = record.capture_config
        live_config.frequency_hz = record.analysis.frequency_hz
        live_config.bandwidth_hint_hz = 200_000
        stop = threading.Event()
        timer = threading.Timer(args.listen_seconds, stop.set)
        timer.start()
        print(f"Ascolto live {live_config.frequency_hz / 1e6:.6f} MHz, volume {args.volume:.0%}", flush=True)
        try:
            summary["live"] = run_live(live_config, "FM", stop,
                                        lambda update: print(json.dumps(update), flush=True), lambda: args.volume)
        finally:
            timer.cancel()
        summary["device_available_after_stop"] = bool(backend.check_device(config.tools_dir, config.serial))
    (out / "fm_corrected_verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if result.error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
