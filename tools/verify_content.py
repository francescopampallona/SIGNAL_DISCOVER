"""Receive-only smoke check of RF classification followed by a content preview."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_discover import backend
from signal_discover.analysis import AnalysisResult, analyze
from signal_discover.audio_content import write_wav
from signal_discover.content import inspect_content
from signal_discover.discovery import ClassifiedSignal
from signal_discover.models import Candidate, CaptureConfig
from signal_discover.reports import export_analysis
from signal_discover.settings import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-mhz", type=float, default=107.2)
    parser.add_argument("--bandwidth-khz", type=float, default=200.)
    parser.add_argument("--previous-analysis", type=Path,
                        help="Reopen a previously classified hardware JSON detail, as the GUI does.")
    args = parser.parse_args()
    settings, warning = load_settings()
    if warning:
        raise RuntimeError(warning)
    config = CaptureConfig(args.frequency_mhz * 1e6, bandwidth_hint_hz=args.bandwidth_khz * 1000,
                           sample_rate=8_000_000, duration_s=.25, demo=False,
                           tools_dir=settings["tools_dir"], serial=settings["serial"],
                           lna_gain=settings["lna_gain"], vga_gain=settings["vga_gain"])
    config.validate()
    stop = threading.Event()
    if args.previous_analysis:
        previous = json.loads(args.previous_analysis.read_text(encoding="utf-8"))
        if previous.get("source") != "hackrf":
            raise ValueError("La verifica reale richiede un precedente rapporto hardware.")
        names = ("frequency_hz", "occupied_bandwidth_hz", "snr_db", "modulation", "confidence",
                 "alternatives", "encryption_status", "encryption_reason", "metrics", "notes")
        arrays = ("spectrum_frequencies_hz", "spectrum_db", "constellation", "time_s",
                  "envelope", "instantaneous_frequency_hz")
        analysis = AnalysisResult(**{name: previous["analysis"][name] for name in names},
                                  **{name: np.empty(0) for name in arrays})
        config.frequency_hz = analysis.frequency_hz
        config.bandwidth_hint_hz = previous["capture_settings"]["bandwidth_hint_hz"]
        analyzed_at = previous.get("analyzed_at", previous["created_at"])
        print(f"Riapertura delle misure RF da {args.previous_analysis}; nuova acquisizione contenuto.", flush=True)
    else:
        print(f"Ricezione e classificazione {args.frequency_mhz:.6f} MHz…", flush=True)
        capture = backend.capture(config, stop)
        analysis = analyze(capture, config.bandwidth_hint_hz)
        del capture
        analyzed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"Modulazione: {analysis.modulation} ({analysis.confidence})", flush=True)
    record = ClassifiedSignal(Candidate(analysis.frequency_hz, config.bandwidth_hint_hz, 0., 0., analysis.snr_db),
                              analysis, config, analyzed_at)
    content = inspect_content(record, stop)
    out = ROOT / "verification"
    out.mkdir(exist_ok=True)
    # A unique stem prevents a failed new reception from appearing to have an old WAV.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    stem = f"content_{args.frequency_mhz:.3f}_{stamp}"
    summary = content.summary()
    if content.audio is not None:
        destination = out / (stem + ".wav")
        write_wav(destination, content.audio, volume=.25)
        summary["wav_file"] = destination.name
    export_analysis(str(out / (stem + ".json")), analysis, False, capture_config=config,
                    modulation_family=record.modulation_family, analyzed_at=record.analyzed_at,
                    content=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if content.error or content.cancelled:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
