import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from signal_discover.analysis import AnalysisResult
from signal_discover.discovery import ClassifiedSignal, DiscoveryResult
from signal_discover.models import Candidate, CaptureConfig, ScanConfig, ScanResult
from signal_discover.reports import export_analysis, export_csv


class ReportTests(unittest.TestCase):
    def test_radio_metadata_exports_verified_text_and_stereo_without_samples(self):
        path = self.directory / "radio.json"
        metadata = dict(stereo_locked=True, stereo_blend=.8, pilot_snr_db=np.float32(24.5),
                        audio_channels=2, received_at="2026-11-27T21:00:00+00:00",
                        rds=dict(pi="1234", station_name="TEST FM", radio_text="Messaggio ricevuto", groups=10))
        export_analysis(str(path), self.analysis(), True, radio_metadata=metadata)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["radio"]["rds"]["station_name"], "TEST FM")
        self.assertTrue(report["radio"]["stereo_locked"])
        self.assertEqual(report["radio"]["pilot_snr_db"], 24.5)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.candidate = Candidate(100_100_000, 100_000, -40, -80, 40, hits=2,
                                   first_seen="2026-11-27T12:00:00+00:00",
                                   last_seen="2026-11-27T12:00:02+00:00")

    def analysis(self, modulation="FM / modulazione angolare possibile", confidence="media"):
        empty = np.empty(0)
        return AnalysisResult(
            frequency_hz=100_101_200, occupied_bandwidth_hz=155_000, snr_db=21.5,
            modulation=modulation, confidence=confidence,
            alternatives=["FSK multilivello"], encryption_status="Indeterminabile",
            encryption_reason="La forma d'onda non dimostra la cifratura.",
            metrics={"fft_resolution_hz": 250.0}, notes=["Stima euristica, senza decoder."],
            spectrum_frequencies_hz=empty, spectrum_db=empty,
            constellation=empty.astype(np.complex64), time_s=empty,
            envelope=empty, instantaneous_frequency_hz=empty,
        )

    def raw_scan(self, demo=False):
        return ScanResult(np.array([100_100_000., 433_920_000.]), np.array([-40., -50.]),
                          [self.candidate, Candidate(433_920_000, 40_000, -50, -85, 35)],
                          completed_sweeps=3, total_sweeps=3, demo=demo)

    def classified(self, analysis=None, demo=False):
        return ClassifiedSignal(self.candidate, analysis or self.analysis(),
                                CaptureConfig(self.candidate.frequency_hz, demo=demo),
                                "2026-11-27T12:00:10+00:00")

    def discovery(self, rows, demo=False):
        return DiscoveryResult(scan=self.raw_scan(demo), signals=rows, attempted=2,
                               total_candidates=2, rejected=1, errors=[], cancelled=False)

    def read_csv(self, result):
        path = self.directory / "frequenze.csv"
        export_csv(str(path), result)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_discovery_exports_only_classified_rows_and_full_hypothesis(self):
        selected = self.classified()
        rows = self.read_csv(self.discovery([selected]))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["source"], "hackrf")
        self.assertEqual(row["record_type"], "classified_signal")
        self.assertEqual(row["modulation_family"], selected.modulation_family)
        self.assertTrue(row["modulation_family"])
        self.assertEqual(row["modulation_hypothesis"], selected.analysis.modulation)
        self.assertEqual(row["confidence"], "media")
        self.assertEqual(float(row["analysis_frequency_hz"]), 100_101_200)
        self.assertEqual(float(row["analysis_bandwidth_hz"]), 155_000)
        self.assertEqual(float(row["analysis_snr_db"]), 21.5)
        self.assertEqual(row["analyzed_at"], selected.analyzed_at)
        self.assertEqual(row["encryption_status"], "Indeterminabile")
        self.assertEqual(row["hits"], "2")
        self.assertEqual(row["completed_sweeps"], "3")

    def test_empty_discovery_does_not_export_raw_candidates(self):
        self.assertEqual(self.read_csv(self.discovery([])), [])

    def test_unknown_and_generic_hypotheses_are_excluded_but_low_confidence_psk_remains(self):
        unknown = self.classified(self.analysis("Non determinata", "bassa"), demo=True)
        generic = self.classified(self.analysis("Segnale complesso: QAM / OFDM possibili", "bassa"), demo=True)
        psk = self.classified(self.analysis("PSK possibile", "bassa"), demo=True)
        self.assertEqual(unknown.modulation_family, "")
        self.assertEqual(generic.modulation_family, "")
        rows = self.read_csv(self.discovery([unknown, generic, psk], demo=True))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["modulation_family"], "PSK")
        self.assertEqual(rows[0]["confidence"], "bassa")
        self.assertEqual(rows[0]["source"], "demo")

    def test_raw_scan_export_keeps_candidate_fields_and_blank_analysis(self):
        rows = self.read_csv(self.raw_scan(demo=True))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["record_type"], "scan_candidate")
        self.assertEqual(rows[0]["source"], "demo")
        self.assertEqual(float(rows[0]["frequency_hz"]), self.candidate.frequency_hz)
        self.assertEqual(float(rows[0]["power_db_relative"]), -40)
        self.assertEqual(rows[0]["first_seen"], self.candidate.first_seen)
        for key in ("modulation_family", "modulation_hypothesis", "confidence",
                    "analysis_frequency_hz", "analysis_bandwidth_hz", "analysis_snr_db",
                    "analyzed_at", "encryption_status"):
            self.assertEqual(rows[0][key], "", key)

    def test_json_preserves_cached_timestamp_uncertainty_and_redacts_device_settings(self):
        selected = self.classified(demo=True)
        scan = ScanConfig(demo=True, serial="private-device", tools_dir="private-tools")
        selected.capture_config.serial = "private-device"
        selected.capture_config.tools_dir = "private-tools"
        path = self.directory / "analisi.json"
        export_analysis(str(path), selected.analysis, True, scan, selected.capture_config,
                        modulation_family=selected.modulation_family, analyzed_at=selected.analyzed_at)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["source"], "demo")
        self.assertEqual(report["analyzed_at"], selected.analyzed_at)
        self.assertIn("created_at", report)
        self.assertEqual(report["analysis"]["modulation_family"], selected.modulation_family)
        self.assertEqual(report["analysis"]["modulation"], selected.analysis.modulation)
        self.assertEqual(report["analysis"]["confidence"], "media")
        self.assertEqual(report["analysis"]["encryption_status"], "Indeterminabile")
        self.assertIn("euristica", report["disclaimer"])
        for section in ("scan_settings", "capture_settings"):
            self.assertNotIn("serial", report[section])
            self.assertNotIn("tools_dir", report[section])
        self.assertNotIn("constellation", report["analysis"])
        self.assertNotIn("spectrum_db", report["analysis"])

    def test_legacy_json_call_handles_nonfinite_metrics_as_json_null(self):
        analysis = self.analysis()
        analysis.metrics.update(invalid=np.float64(np.nan), overflow=float("inf"), count=np.int64(3))
        path = self.directory / "legacy.json"
        export_analysis(str(path), analysis, False)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["source"], "hackrf")
        self.assertNotIn("analyzed_at", report)
        self.assertNotIn("modulation_family", report["analysis"])
        self.assertIsNone(report["analysis"]["metrics"]["invalid"])
        self.assertIsNone(report["analysis"]["metrics"]["overflow"])
        self.assertEqual(report["analysis"]["metrics"]["count"], 3)


if __name__ == "__main__":
    unittest.main()
