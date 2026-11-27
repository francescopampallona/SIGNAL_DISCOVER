"""Small, portable exports. Raw IQ and large plotting arrays are never embedded."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Union

import numpy as np

from .models import ScanConfig, ScanResult

if TYPE_CHECKING:
    from .discovery import DiscoveryResult


def export_csv(path: str, result: Union[ScanResult, "DiscoveryResult"]) -> None:
    """Export classified rows, or raw candidates for the hardware test utility.

    A discovery snapshot holds the original energy detections under ``scan``;
    those must never leak into the user-facing list of classified signals.
    """
    fields = ["source", "frequency_hz", "bandwidth_hz", "power_db_relative",
              "noise_db_relative", "snr_db_estimate", "hits", "completed_sweeps",
              "first_seen", "last_seen", "modulation_family", "modulation_hypothesis",
              "confidence", "analysis_frequency_hz", "analysis_bandwidth_hz",
              "analysis_snr_db", "analyzed_at", "encryption_status", "record_type"]
    classified = not isinstance(result, ScanResult)
    scan = result.scan if classified else result
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in result.signals:
            candidate = item.candidate if classified else item
            row = dict(source="demo" if scan.demo else "hackrf",
                       frequency_hz=candidate.frequency_hz, bandwidth_hz=candidate.bandwidth_hz,
                       power_db_relative=candidate.power_db, noise_db_relative=candidate.noise_db,
                       snr_db_estimate=candidate.snr_db, hits=candidate.hits,
                       completed_sweeps=scan.completed_sweeps,
                       first_seen=candidate.first_seen, last_seen=candidate.last_seen,
                       record_type="classified_signal" if classified else "scan_candidate")
            if classified:
                family = item.modulation_family
                if not family:
                    continue
                analysis = item.analysis
                row.update(modulation_family=family, modulation_hypothesis=analysis.modulation,
                           confidence=analysis.confidence, analysis_frequency_hz=analysis.frequency_hz,
                           analysis_bandwidth_hz=analysis.occupied_bandwidth_hz,
                           analysis_snr_db=analysis.snr_db, analyzed_at=item.analyzed_at,
                           encryption_status=analysis.encryption_status)
            writer.writerow(row)


def _clean(value):
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def export_analysis(path: str, analysis, demo: bool, scan_config: ScanConfig = None,
                    capture_config=None, modulation_family: str = None,
                    analyzed_at: str = None, content: dict = None, radio_metadata: dict = None) -> None:
    names = ("frequency_hz", "occupied_bandwidth_hz", "snr_db", "modulation", "confidence",
             "alternatives", "encryption_status", "encryption_reason", "metrics", "notes")
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "demo" if demo else "hackrf",
        "analysis": {name: getattr(analysis, name) for name in names},
        "disclaimer": "Classificazione RF euristica; confidenza non calibrata. "
                      "Gli eventuali contenuti decodificati sono riportati separatamente; cifratura non determinabile.",
    }
    if modulation_family:
        report["analysis"]["modulation_family"] = modulation_family
    if analyzed_at:
        report["analyzed_at"] = analyzed_at
    if content is not None:
        report["content"] = content
    if radio_metadata is not None:
        report["radio"] = radio_metadata
    if scan_config is not None:
        config = asdict(scan_config)
        config.pop("tools_dir", None)
        config.pop("serial", None)
        report["scan_settings"] = config
    if capture_config is not None:
        config = asdict(capture_config)
        config.pop("tools_dir", None)
        config.pop("serial", None)
        report["capture_settings"] = config
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(_clean(report), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
