"""Receive-only check of the automatic classification workflow in the FM band."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_discover.discovery import discover
from signal_discover.models import CaptureConfig, ScanConfig
from signal_discover.reports import export_analysis, export_csv
from signal_discover.settings import load_settings


def main():
    settings, warning = load_settings()
    if warning:
        raise RuntimeError(warning)
    config = ScanConfig(start_mhz=88, end_mhz=108, bin_width_hz=25_000,
                        sweeps=3, threshold_db=15, min_hits=2,
                        tools_dir=settings["tools_dir"], serial=settings["serial"],
                        lna_gain=settings["lna_gain"], vga_gain=settings["vga_gain"], demo=False)
    template = CaptureConfig(100e6, sample_rate=8_000_000, duration_s=.25)
    stop = threading.Event()

    def update(event):
        print(event.message, flush=True)

    result = discover(config, template, stop, update)
    out = ROOT / "verification"
    out.mkdir(exist_ok=True)
    export_csv(str(out / "automatic_frequenze.csv"), result)
    summary = {"source": "hackrf", "created_at": datetime.now(timezone.utc).isoformat(),
               "start_mhz": config.start_mhz, "end_mhz": config.end_mhz,
               "threshold_db": config.threshold_db, "minimum_hits": config.min_hits,
               "completed_sweeps": result.scan.completed_sweeps,
               "candidate_count": result.total_candidates, "analyzed_count": result.attempted,
               "classified_count": len(result.signals), "rejected_count": result.rejected,
               "errors": result.errors, "fatal_error": result.error, "cancelled": result.cancelled,
               "families": [record.modulation_family for record in result.signals]}
    (out / "automatic_verifica.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    if result.signals:
        record = result.signals[0]
        export_analysis(str(out / "automatic_dettaglio.json"), record.analysis, False, config,
                        record.capture_config, modulation_family=record.modulation_family,
                        analyzed_at=record.analyzed_at)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if result.error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
