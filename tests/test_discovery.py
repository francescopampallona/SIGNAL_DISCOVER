from dataclasses import replace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from signal_discover.analysis import AnalysisResult
from signal_discover import discovery
from signal_discover.models import Candidate, Capture, CaptureConfig, ScanConfig, ScanResult, ScanUpdate


def analysis(label="AM possibile", confidence="media"):
    return AnalysisResult(
        frequency_hz=100e6, occupied_bandwidth_hz=10_000., snr_db=20.,
        modulation=label, confidence=confidence, alternatives=[],
        encryption_status="Indeterminabile", encryption_reason="Nessun decoder",
        metrics={}, notes=[], spectrum_frequencies_hz=np.array([99e6, 100e6]),
        spectrum_db=np.array([-80., -30.]), constellation=np.array([1 + 0j]),
        time_s=np.array([0.]), envelope=np.array([1.]), instantaneous_frequency_hz=np.array([0.]),
    )


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.config = ScanConfig(demo=True)
        self.template = CaptureConfig(100e6)
        self.candidates = [Candidate(100e6, 100_000, -40, -80, 40),
                           Candidate(200e6, 200_000, -30, -80, 50),
                           Candidate(300e6, 300_000, -50, -80, 30)]
        self.scan = ScanResult(np.array([100e6, 200e6, 300e6]),
                               np.array([-40., -30., -50.]), self.candidates, 3, 3, True)
        self.iq = Capture(np.ones(4096, dtype=np.complex64), 8_000_000, 100e6, 100e6, True)

    def run_discovery(self, scan=None, labels=None, on_update=None, **kwargs):
        updates = []
        callback = on_update or updates.append
        with patch.object(discovery.backend, "scan", return_value=scan or self.scan), \
                patch.object(discovery.backend, "capture", return_value=self.iq) as capture, \
                patch.object(discovery, "analyze", side_effect=labels or [analysis()] * 3):
            result = discovery.discover(self.config, self.template, self.stop, callback, **kwargs)
        return result, updates, capture

    def test_only_specific_families_survive_and_confidence_is_preserved(self):
        result, updates, capture = self.run_discovery(labels=[
            analysis("Non determinata"), analysis("Segnale complesso: QAM / OFDM possibili"),
            analysis("PSK possibile", "bassa"),
        ])
        self.assertEqual(result.attempted, 3)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(len(result.signals), 1)
        self.assertEqual(result.signals[0].modulation_family, "PSK")
        self.assertEqual(result.signals[0].analysis.confidence, "bassa")
        self.assertEqual([row.signal for row in updates if row.signal], result.signals)
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(updates[-1].progress, 1.)

    def test_exact_family_mapping_excludes_unknown_future_labels(self):
        expected = {
            "AM possibile": "AM", "Portante / CW possibile": "CW", "ASK / OOK possibile": "ASK / OOK",
            "FM / modulazione angolare possibile": "FM", "FSK a due livelli possibile": "FSK",
            "FM broadcast stereo (pilota 19 kHz rilevato)": "FM",
            "FM broadcast mono possibile": "FM",
            "PSK possibile": "PSK",
        }
        for label, family in expected.items():
            self.assertEqual(discovery.modulation_family(analysis(label)), family)
        self.assertIsNone(discovery.modulation_family(analysis("QAM sconosciuta")))

    def test_overlapping_broadcast_detections_do_not_duplicate_one_station(self):
        label = "FM broadcast stereo (pilota 19 kHz rilevato)"
        result, _, _ = self.run_discovery(labels=[
            replace(analysis(label), frequency_hz=98.7e6),
            replace(analysis(label), frequency_hz=98.73e6),
            replace(analysis(label), frequency_hz=98.8e6),
        ])
        self.assertEqual([item.analysis.frequency_hz for item in result.signals], [98.7e6, 98.8e6])
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.attempted, 3)

    def test_strongest_first_and_scan_device_settings_are_snapshotted(self):
        self.config = replace(self.config, tools_dir="C:/hackrf", serial="abcd", lna_gain=24, vga_gain=32)
        self.template = CaptureConfig(3e9, sample_rate=10_000_000, duration_s=.5,
                                      tools_dir="wrong", serial="ffff", demo=False)
        result, _, capture = self.run_discovery()
        calls = [entry.args[0] for entry in capture.call_args_list]
        self.assertEqual([entry.frequency_hz for entry in calls], [200e6, 100e6, 300e6])
        self.assertEqual([entry.bandwidth_hint_hz for entry in calls], [200_000, 200_000, 300_000])
        for entry in calls:
            self.assertEqual((entry.tools_dir, entry.serial, entry.lna_gain, entry.vga_gain),
                             ("C:/hackrf", "abcd", 24, 32))
            self.assertEqual((entry.sample_rate, entry.duration_s, entry.demo), (10_000_000, .5, True))
        self.assertEqual(self.template.frequency_hz, 3e9)
        self.assertEqual(self.template.serial, "ffff")
        self.assertIsNot(result.signals[0].candidate, self.candidates[1])

    def test_cache_detaches_plot_views_from_large_backing_arrays(self):
        large = np.arange(1_000_000, dtype=np.float32).astype(np.complex64)
        original = replace(analysis(), constellation=large[::1000])
        result, _, _ = self.run_discovery(labels=[original, analysis(), analysis()])
        cached = result.signals[0].analysis
        np.testing.assert_array_equal(cached.constellation, original.constellation)
        self.assertIsNone(cached.constellation.base)
        self.assertEqual(cached.constellation.nbytes, original.constellation.nbytes)
        large[0] = -1
        self.assertEqual(cached.constellation[0], 0)

    def test_recognized_rows_stream_before_next_acquisition(self):
        observed = []

        def capture(cfg, stop):
            observed.append(("capture", cfg.frequency_hz))
            return self.iq

        def update(event):
            if event.signal:
                observed.append(("result", event.signal.candidate.frequency_hz))

        with patch.object(discovery.backend, "scan", return_value=self.scan), \
                patch.object(discovery.backend, "capture", side_effect=capture), \
                patch.object(discovery, "analyze", return_value=analysis()):
            discovery.discover(self.config, self.template, self.stop, update)
        self.assertEqual([kind for kind, _ in observed], ["capture", "result"] * 3)

    def test_service_requests_share_the_worker_and_never_overlap_candidate_acquisitions(self):
        events = []
        worker_thread = threading.get_ident()
        radio_lock = threading.Lock()
        servicing = False
        content_frequency = 900e6

        def acquire(cfg, stop):
            self.assertIs(stop, self.stop)
            self.assertEqual(threading.get_ident(), worker_thread)
            is_content = cfg.frequency_hz == content_frequency
            self.assertEqual(servicing, is_content)
            # Both kinds of acquisition compete for the same device lease. A
            # concurrent or nested call must fail instead of waiting silently.
            acquired = radio_lock.acquire(blocking=False)
            self.assertTrue(acquired, "Acquisizioni radio sovrapposte")
            try:
                label = "content" if is_content else f"candidate:{cfg.frequency_hz / 1e6:g}"
                events.extend((label + ":start", label + ":end"))
                return self.iq
            finally:
                if acquired:
                    radio_lock.release()

        def service(stop):
            nonlocal servicing
            self.assertIs(stop, self.stop)
            self.assertEqual(threading.get_ident(), worker_thread)
            self.assertFalse(radio_lock.locked())
            self.assertFalse(servicing)
            servicing = True
            events.append("service:start")
            try:
                discovery.backend.capture(replace(self.template, frequency_hz=content_frequency), stop)
            finally:
                servicing = False
                events.append("service:end")

        def classify(*args, **kwargs):
            self.assertEqual(threading.get_ident(), worker_thread)
            self.assertFalse(radio_lock.locked())
            self.assertFalse(servicing)
            events.append("analyze")
            return analysis()

        def update(event):
            if event.signal is not None:
                events.append("publish")

        with patch.object(discovery.backend, "scan", return_value=self.scan), \
                patch.object(discovery.backend, "capture", side_effect=acquire) as capture, \
                patch.object(discovery, "analyze", side_effect=classify):
            result = discovery.discover(self.config, self.template, self.stop, update,
                                        service_requests=service)

        service_events = ["service:start", "content:start", "content:end", "service:end"]
        expected = []
        for frequency in (200, 100, 300):
            expected.extend(service_events)
            expected.extend((f"candidate:{frequency}:start", f"candidate:{frequency}:end",
                             "analyze", "publish"))
        expected.extend(service_events)
        self.assertEqual(events, expected)
        self.assertEqual(capture.call_count, 7)  # Three candidate + four content acquisitions.
        self.assertEqual(result.attempted, 3)
        self.assertEqual(len(result.signals), 3)
        self.assertFalse(result.cancelled)

    def test_service_cancellation_before_first_capture_never_opens_candidate(self):
        service = Mock(side_effect=lambda stop: stop.set())
        result, _, capture = self.run_discovery(service_requests=service)
        service.assert_called_once_with(self.stop)
        capture.assert_not_called()
        self.assertTrue(result.cancelled)
        self.assertEqual(result.attempted, 0)
        self.assertEqual(result.signals, [])

    def test_service_cancellation_between_candidates_preserves_completed_result(self):
        calls = []

        def service(stop):
            calls.append(stop)
            if len(calls) == 2:
                stop.set()

        result, _, capture = self.run_discovery(service_requests=service)
        self.assertEqual(calls, [self.stop, self.stop])
        self.assertTrue(result.cancelled)
        self.assertEqual(result.attempted, 1)
        self.assertEqual(capture.call_count, 1)
        self.assertEqual(len(result.signals), 1)
        self.assertEqual(result.signals[0].candidate.frequency_hz, 200e6)

    def test_final_service_runs_after_last_result_and_can_cancel_without_losing_results(self):
        published = []
        service_seen = []

        def service(stop):
            service_seen.append(len(published))
            if len(published) == 3:
                stop.set()

        def update(event):
            if event.signal is not None:
                published.append(event.signal)

        result, _, capture = self.run_discovery(on_update=update, service_requests=service)
        self.assertEqual(service_seen, [0, 1, 2, 3])
        self.assertEqual(result.signals, published)
        self.assertEqual(result.attempted, 3)
        self.assertEqual(capture.call_count, 3)
        self.assertTrue(result.cancelled)

    def test_cancel_after_one_result_retains_cache_and_stops_radio(self):
        def update(event):
            if event.signal:
                self.stop.set()

        result, _, capture = self.run_discovery(on_update=update)
        self.assertTrue(result.cancelled)
        self.assertEqual(capture.call_count, 1)
        self.assertEqual(len(result.signals), 1)
        self.assertEqual(result.attempted, 1)

    def test_cancel_during_dsp_does_not_publish_inflight_result(self):
        def cancel(*args, **kwargs):
            self.stop.set()
            return analysis()

        with patch.object(discovery.backend, "scan", return_value=self.scan), \
                patch.object(discovery.backend, "capture", return_value=self.iq) as capture, \
                patch.object(discovery, "analyze", side_effect=cancel):
            result = discovery.discover(self.config, self.template, self.stop, lambda _: None)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.signals, [])
        self.assertEqual(capture.call_count, 1)

    def test_cancelled_sweep_never_acquires_a_candidate(self):
        def scan(config, stop, callback):
            callback(ScanUpdate(.5, "partial", replace(self.scan, completed_sweeps=1)))
            stop.set()
            return replace(self.scan, completed_sweeps=1)

        service = Mock()
        with patch.object(discovery.backend, "scan", side_effect=scan), \
                patch.object(discovery.backend, "capture") as capture:
            result = discovery.discover(self.config, self.template, self.stop, lambda _: None,
                                        service_requests=service)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.scan.completed_sweeps, 1)
        capture.assert_not_called()
        service.assert_not_called()

    def test_disconnection_aborts_without_discarding_previous_analysis(self):
        service = Mock()
        with patch.object(discovery.backend, "scan", return_value=self.scan), \
                patch.object(discovery.backend, "capture", side_effect=[self.iq, RuntimeError("USB scollegato")]) as capture, \
                patch.object(discovery, "analyze", return_value=analysis()):
            result = discovery.discover(self.config, self.template, self.stop, lambda _: None,
                                        service_requests=service)
        self.assertIn("USB scollegato", result.error)
        self.assertEqual(len(result.signals), 1)
        self.assertEqual(capture.call_count, 2)
        self.assertEqual(result.attempted, 2)
        self.assertFalse(result.cancelled)
        self.assertEqual(service.call_count, 2)  # No final content request after a fatal device error.

    def test_invalid_channel_is_skipped_and_next_candidate_is_processed(self):
        result, updates, capture = self.run_discovery(labels=[ValueError("Campioni insufficienti"),
                                                            analysis(), analysis("Non determinata")])
        self.assertEqual(result.rejected, 2)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("Campioni insufficienti", result.errors[0])
        self.assertEqual(len(result.signals), 1)
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(updates[-1].error_count, 1)

    def test_no_candidates_completes_without_capture(self):
        empty = replace(self.scan, signals=[])
        result, updates, capture = self.run_discovery(scan=empty)
        self.assertEqual(result.total_candidates, 0)
        self.assertEqual(result.signals, [])
        self.assertEqual(updates[-1].progress, 1.)
        capture.assert_not_called()

    def test_cancelled_before_start_does_not_open_device(self):
        self.stop.set()
        with patch.object(discovery.backend, "scan") as scan:
            result = discovery.discover(self.config, self.template, self.stop, lambda _: None)
        self.assertTrue(result.cancelled)
        scan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
