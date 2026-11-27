"""Bounded receive-only test of live stereo/RDS; does not change preferences."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_discover import backend
from signal_discover.live_audio import run_live
from signal_discover.models import CaptureConfig
from signal_discover.settings import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-mhz", type=float, default=98.7)
    parser.add_argument("--seconds", type=float, default=35.)
    parser.add_argument("--volume", type=float, default=0.)
    parser.add_argument("--lna", type=int, default=32)
    parser.add_argument("--vga", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120 or not 0 <= args.volume <= 1:
        parser.error("Durata 1–120 secondi e volume 0–1.")
    settings, _ = load_settings()
    config = CaptureConfig(args.frequency_mhz * 1e6, tools_dir=settings["tools_dir"],
                           serial=settings["serial"], lna_gain=args.lna,
                           vga_gain=args.vga, bandwidth_hint_hz=200000)
    config.validate()
    stop = threading.Event()
    requested = []
    updates = []

    def finish():
        requested.append(time.monotonic())
        stop.set()

    def update(stats):
        item = {key: stats.get(key) for key in ("state", "elapsed_s", "audio_channels",
                "stereo_locked", "stereo_blend", "pilot_snr_db", "rds", "error")}
        updates.append(item)
        if len(updates) % 4 == 0 or stats["state"] in ("stopped", "error"):
            print(json.dumps(item, ensure_ascii=False), flush=True)

    report = dict(recorded_at=datetime.now(timezone.utc).isoformat(),
                  frequency_mhz=args.frequency_mhz, lna=args.lna, vga=args.vga,
                  volume=args.volume, requested_seconds=args.seconds)
    timer = threading.Timer(args.seconds, finish)
    timer.start()
    try:
        report["result"] = run_live(config, "FM", stop, update, lambda: args.volume)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        stop.set()
        timer.cancel()
        report["stop_latency_s"] = time.monotonic() - requested[0] if requested else None
        try:
            report["receiver_available_after_stop"] = bool(backend.check_device(settings["tools_dir"], settings["serial"]))
        except Exception as exc:
            report["receiver_available_after_stop"] = False
            report["device_check_error"] = str(exc)
        report["updates"] = updates
        destination = ROOT / "verification" / "stereo_rds_live.json"
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Rapporto: {destination}", flush=True)


if __name__ == "__main__":
    main()
