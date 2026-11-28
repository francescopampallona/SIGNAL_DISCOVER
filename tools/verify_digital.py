"""Bounded, receive-only verification; never changes saved app preferences."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_discover.digital_broadcast import search
from signal_discover.digital_channels import PROFILES
from signal_discover.models import CaptureConfig
from signal_discover.settings import load_settings, DEFAULT_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("dab", "tv", "all"), default="all")
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--lna", type=int)
    parser.add_argument("--vga", type=int)
    parser.add_argument("--output", type=Path, default=Path("verification/digital_rx.json"))
    args = parser.parse_args()
    if not 1 <= args.seconds <= 30:
        parser.error("Use 1–30 seconds per channel")
    saved, warning = load_settings(DEFAULT_PATH)
    config = CaptureConfig(192352000, tools_dir=saved["tools_dir"], serial=saved["serial"],
                           lna_gain=saved["lna_gain"] if args.lna is None else args.lna,
                           vga_gain=saved["vga_gain"] if args.vga is None else args.vga)
    config.validate()
    profile = {"dab": "Rai · radio DAB+", "tv": "Rai · TV digitale", "all": "Rai · Caltagirone (radio e TV)"}[args.family]
    stop = threading.Event()
    attempts = 2 if config.lna_gain < 32 and config.vga_gain < 32 else 1
    timer = threading.Timer(len(PROFILES[profile]) * attempts * (args.seconds + 9) + 20, stop.set)
    timer.daemon = True
    timer.start()
    statuses = {}
    def update(row):
        signature = (row["message"], len(row.get("services", ())))
        if signature != statuses.get(row["key"]):
            print(f"{row['channel']} {row['frequency_hz'] / 1e6:.6f} MHz: {row['message']}", flush=True)
            if row.get("error"):
                print(row["error"], flush=True)
            statuses[row["key"]] = signature
    started = time.monotonic()
    try:
        result = search(profile, config, stop, update, timeout_s=args.seconds)
    finally:
        timer.cancel()
    result.update(started_at=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic() - started,
                  config=asdict(config), settings_warning=warning)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
