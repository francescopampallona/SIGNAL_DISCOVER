"""Live receiver scheduling with withdrawn Tk, fake radio and no audio output."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np

from signal_discover.analysis import AnalysisResult
from signal_discover.content import ContentResult
from signal_discover.discovery import ClassifiedSignal, DiscoveryResult
from signal_discover.gui import Application
from signal_discover.models import Candidate, Capture, CaptureConfig, ScanResult


def record(frequency=100.1e6, modulation="FM / modulazione angolare possibile", bandwidth=200_000.):
    points = np.arange(8, dtype=float)
    analysis = AnalysisResult(
        frequency, bandwidth, 30., modulation, "media", [], "Indeterminabile", "", {}, [],
        frequency + points * 1000, points - 50, (points + 1j * points).astype(np.complex64),
        points / 48000, np.ones(8), points * 100)
    return ClassifiedSignal(Candidate(frequency, bandwidth, -20., -50., 30.), analysis,
                            CaptureConfig(frequency, demo=True, bandwidth_hint_hz=bandwidth),
                            "2026-11-27T00:00:00+00:00")


class RadioOwnership:
    def __init__(self):
        self.active = None
        self.calls = []
        self.threads = set()
        self.lock = threading.Lock()

    @contextmanager
    def use(self, label):
        with self.lock:
            if self.active is not None:
                raise AssertionError(f"Concurrent radio owners: {self.active} and {label}")
            self.active = label
            self.calls.append(label)
            self.threads.add(threading.get_ident())
        try:
            yield
        finally:
            with self.lock:
                self.active = None


class GuiLiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.gates = []
        self.destroyed = threading.Event()
        self.errors = []
        self.patch("signal_discover.content_view.AudioPlayer", return_value=Mock())
        self.run_live = self.patch("signal_discover.gui.run_live", side_effect=AssertionError("Unexpected live receiver"))
        self.capture = self.patch("signal_discover.backend.capture", side_effect=AssertionError("Unexpected IQ capture"))
        self.scan = self.patch("signal_discover.backend.scan", side_effect=AssertionError("Unexpected sweep"))
        self.inspect = self.patch("signal_discover.gui.inspect_content",
                                  side_effect=lambda entry, stop: ContentResult(entry.analysis.frequency_hz, demo=True))
        self.patch("signal_discover.gui.messagebox.showerror", side_effect=lambda *args, **kwargs: self.errors.append(args))
        try:
            self.app = Application(demo=True, settings_path=Path(self.temporary.name) / "settings.json")
        except tk.TclError as exc:
            self.skipTest(f"Display Tk non disponibile: {exc}")
        self.app.withdraw()
        self.app.update_idletasks()
        self.app.report_callback_exception = lambda *args: self.errors.append(args)
        self.app.bind("<Destroy>", lambda event: self.destroyed.set() if event.widget is self.app else None, add="+")
        self.addCleanup(self.cleanup_app)

    def patch(self, target, **kwargs):
        patcher = patch(target, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    def gate(self):
        gate = threading.Event()
        self.gates.append(gate)
        return gate

    def cleanup_app(self):
        for gate in self.gates:
            gate.set()
        self.app.live_stop_event.set()
        self.app.stop_event.set()
        if self.app.worker:
            self.app.worker.join(timeout=4)
            self.assertFalse(self.app.worker.is_alive(), "Radio worker was not released")
        if not self.destroyed.is_set():
            self.app.update_idletasks()
            self.app.destroy()

    def pump_until(self, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline and not self.destroyed.is_set():
            self.app.update()
            time.sleep(.005)
        if not self.destroyed.is_set():
            self.app.update()
        self.assertTrue(predicate(), "Live GUI operation did not reach the expected state")
        self.assertEqual(self.errors, [])

    def prepare(self, entry=None):
        entry = entry or record()
        self.app.analysis_record = entry
        self.app.last_capture_config = entry.capture_config
        self.app._update_live_available()
        return entry

    def blocking_live(self, on_stop=None, cleanup_gate=None):
        def receive(config, family, stop, on_update, volume):
            on_update(dict(state="playing", message="Fake live receiver"))
            if not stop.wait(4):
                raise AssertionError("Live stop was never signalled")
            if on_stop is not None:
                on_stop.set()
            if cleanup_gate is not None and not cleanup_gate.wait(4):
                raise AssertionError("Cleanup gate was never released")
            return dict(cancelled=True, frequency_hz=config.frequency_hz)
        self.run_live.side_effect = receive

    def test_discovery_queues_live_after_capture_and_resumes_on_stop_with_one_owner(self):
        app = self.app
        entries = [record(100e6 + index * 1e6) for index in range(3)]
        self.scan.side_effect = None
        self.scan.return_value = ScanResult(np.array([100e6, 101e6, 102e6]), np.array([-20., -30., -40.]),
                                            [entry.candidate for entry in entries], 1, 1, True)
        owner = RadioOwnership()
        capture_gate = self.gate()
        second_capture = threading.Event()
        capture_calls = []

        def acquire(config, stop):
            with owner.use(("capture", config.frequency_hz)):
                capture_calls.append(config.frequency_hz)
                if len(capture_calls) == 2:
                    second_capture.set()
                    if not capture_gate.wait(4):
                        raise AssertionError("Capture gate was never released")
                return Capture(np.ones(16, np.complex64), config.sample_rate,
                               config.frequency_hz, config.frequency_hz, True)

        def receive(config, family, stop, on_update, volume):
            with owner.use(("live", config.frequency_hz)):
                on_update(dict(state="playing", message="Live owns the receiver"))
                if not stop.wait(4):
                    raise AssertionError("Live did not stop")
                return dict(cancelled=True)

        self.capture.side_effect = acquire
        self.run_live.side_effect = receive
        self.patch("signal_discover.discovery.analyze", side_effect=lambda iq, **kwargs: record(iq.requested_hz).analysis)
        app.start_scan()
        self.pump_until(lambda: second_capture.is_set() and bool(app.table_records))
        app.table.selection_set(app.table.get_children()[0])
        self.pump_until(lambda: app.analysis_record is not None)
        app.content_panel.live_start_button.invoke()
        self.assertEqual(app.live_state, "pending")
        self.run_live.assert_not_called()
        self.inspect.assert_not_called()
        capture_gate.set()
        self.pump_until(lambda: app.live_state == "playing")
        self.assertEqual(len(capture_calls), 2)
        self.assertEqual(app.busy, "discovery")
        self.assertFalse(app.stop_event.is_set())
        app.content_panel.live_stop_button.invoke()
        self.pump_until(lambda: app.busy is None)
        self.assertEqual(capture_calls, [100e6, 101e6, 102e6])
        self.assertEqual([item[0] for item in owner.calls], ["capture", "capture", "live", "capture"])
        self.assertEqual(len(owner.threads), 1)
        self.assertEqual(app.discovery_result.attempted, 3)
        self.assertFalse(app.discovery_result.cancelled)
        self.assertEqual(app.live_state, "idle")
        self.inspect.assert_not_called()

    def test_pending_live_stop_skips_receiver_start_and_cleans_queue(self):
        self.prepare()
        gate = self.gate()
        self.app._launch("content", lambda stop: gate.wait(4))
        self.app.content_panel.live_start_button.invoke()
        self.assertEqual(self.app.live_state, "pending")
        self.app.content_panel.live_stop_button.invoke()
        self.assertEqual(self.app.live_state, "stopping")
        self.assertTrue(self.app.live_stop_event.is_set())
        gate.set()
        self.pump_until(lambda: self.app.busy is None and self.app.live_state == "idle")
        self.run_live.assert_not_called()
        self.assertIsNone(self.app.live_request)
        self.assertIsNone(self.app.live_key)
        self.assertEqual(str(self.app.content_panel.live_start_button.cget("state")), "normal")

    def test_global_stop_waits_for_live_cleanup_and_discards_content(self):
        entry = self.prepare()
        stopped, cleanup_gate = threading.Event(), self.gate()
        self.blocking_live(stopped, cleanup_gate)
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: self.app.live_state == "playing")
        self.app.content_requests.put((id(entry), entry))
        self.app.stop()
        self.pump_until(stopped.is_set)
        self.assertTrue(self.app.stop_event.is_set())
        self.assertTrue(self.app.live_stop_event.is_set())
        self.assertEqual(self.app.busy, "radio")
        cleanup_gate.set()
        self.pump_until(lambda: self.app.busy is None)
        self.assertTrue(self.app.content_requests.empty())
        self.assertIsNone(self.app.live_request)
        self.assertEqual(self.app.live_state, "idle")
        self.inspect.assert_not_called()

    def test_global_stop_discards_live_request_still_waiting_for_radio(self):
        self.prepare()
        self.app._launch("content", lambda stop: stop.wait(4))
        self.app.content_panel.live_start_button.invoke()
        self.assertEqual(self.app.live_state, "pending")
        self.app.stop()
        self.pump_until(lambda: self.app.busy is None)
        self.run_live.assert_not_called()
        self.assertIsNone(self.app.live_request)
        self.assertIsNone(self.app.live_key)
        self.assertTrue(self.app.live_stop_event.is_set())
        self.assertEqual(self.app.live_state, "idle")

    def test_live_error_does_not_abort_discovery_worker(self):
        self.prepare()
        allow_service = self.gate()
        resumed = threading.Event()
        empty_scan = ScanResult(np.empty(0), np.empty(0), [], 1, 1, True)

        def survey(stop):
            if not allow_service.wait(4):
                raise AssertionError("Survey gate was never released")
            self.app._service_radio(stop)
            resumed.set()
            return DiscoveryResult(empty_scan)

        self.run_live.side_effect = RuntimeError("Audio device unavailable")
        self.app._launch("discovery", survey)
        self.app.content_panel.live_start_button.invoke()
        allow_service.set()
        self.pump_until(lambda: self.app.busy is None)
        self.assertTrue(resumed.is_set())
        self.assertFalse(self.app.stop_event.is_set())
        self.assertFalse(self.app.discovery_result.cancelled)
        self.assertIsNone(self.app.discovery_result.error)
        self.assertEqual(self.app.live_state, "error")
        self.assertIn("Audio device unavailable", self.app.content_panel.live_status.get())
        self.assertEqual(str(self.app.content_panel.live_start_button.cget("state")), "normal")

    def test_close_does_not_destroy_tk_until_receiver_releases(self):
        self.prepare()
        stopped, cleanup_gate = threading.Event(), self.gate()
        self.blocking_live(stopped, cleanup_gate)
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: self.app.live_state == "playing")
        self.app._close()
        self.pump_until(stopped.is_set)
        self.assertFalse(self.destroyed.is_set())
        self.assertTrue(self.app.closing)
        self.assertTrue(self.app.stop_event.is_set())
        self.assertTrue(self.app.live_stop_event.is_set())
        cleanup_gate.set()
        self.pump_until(self.destroyed.is_set)
        self.assertFalse(self.app.worker.is_alive())

    def test_row_change_stops_old_stream_and_never_autostarts_new_one(self):
        first, second = record(100e6), record(101e6)
        self.app._add_classified(first)
        self.app._add_classified(second)
        self.app.table.selection_set("0")
        self.pump_until(lambda: self.app.analysis_record is first and self.app.busy is None)
        self.blocking_live()
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: self.app.live_state == "playing")
        old_stop = self.app.live_stop_event
        self.app.table.selection_set("1")
        self.pump_until(lambda: self.app.analysis_record is second and self.app.busy is None)
        self.assertTrue(old_stop.is_set())
        self.run_live.assert_called_once()
        self.assertEqual(self.run_live.call_args.args[0].frequency_hz, 100e6)
        self.assertEqual(self.app.live_state, "idle")
        self.assertEqual(self.app.content_panel.result.frequency_hz, 101e6)
        self.assertEqual(str(self.app.content_panel.live_start_button.cget("state")), "normal")

    def test_volume_callback_reaches_running_receiver_and_error_allows_retry(self):
        self.prepare()
        read_volume = self.gate()
        observed = []

        def receive(config, family, stop, on_update, volume):
            observed.append(volume())
            on_update(dict(state="playing", message="Waiting for volume update"))
            if not read_volume.wait(4):
                raise AssertionError("Volume gate was never released")
            observed.append(volume())
            raise RuntimeError("Audio output disconnected")

        self.run_live.side_effect = receive
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: self.app.live_state == "playing")
        self.app.content_panel.volume.set(70.)
        read_volume.set()
        self.pump_until(lambda: self.app.busy is None)
        self.assertEqual(observed, [.25, .7])
        self.assertEqual(self.app.live_state, "error")
        self.assertIn("Audio output disconnected", self.app.content_panel.live_status.get())
        self.assertIsNone(self.app.live_key)
        self.assertIsNone(self.app.live_request)
        self.assertEqual(str(self.app.content_panel.live_start_button.cget("state")), "normal")
        self.blocking_live()
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: self.app.live_state == "playing")
        self.app._stop_live()
        self.pump_until(lambda: self.app.busy is None)
        self.assertEqual(self.run_live.call_count, 2)

    def test_unknown_manual_frequency_in_broadcast_band_exposes_explicit_fm_attempt(self):
        self.prepare(record(100.1e6, modulation="Indeterminata", bandwidth=12_500.))
        self.assertEqual(self.app._live_mode(), ("FM", 200_000., "FM larga · tentativo manuale"))
        self.assertIn("tentativo manuale", self.app.content_panel.live_mode.get())
        self.assertEqual(str(self.app.content_panel.live_start_button.cget("state")), "normal")
        self.blocking_live()
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: self.app.live_state == "playing")
        config, family = self.run_live.call_args.args[:2]
        self.assertEqual((config.frequency_hz, config.bandwidth_hint_hz, config.sample_rate, family),
                         (100.1e6, 200_000., 8_000_000, "FM"))
        self.app._stop_live()
        self.pump_until(lambda: self.app.busy is None)
        self.prepare(record(144e6, modulation="Indeterminata"))
        self.assertIsNone(self.app._live_mode())
        self.assertEqual(str(self.app.content_panel.live_start_button.cget("state")), "disabled")

    def test_stop_does_not_hide_receiver_cleanup_failure(self):
        self.prepare()

        def receive(config, family, stop, on_update, volume):
            on_update(dict(state="playing", message="Ascolto"))
            if not stop.wait(4):
                raise AssertionError("Stop non ricevuto")
            raise RuntimeError("Errore di chiusura USB")

        self.run_live.side_effect = receive
        self.app._start_live()
        self.pump_until(lambda: self.app.live_state == "playing")
        self.app._stop_live()
        self.pump_until(lambda: self.app.busy is None)
        self.assertEqual(self.app.live_state, "error")
        self.assertIn("Errore di chiusura USB", self.app.content_panel.live_status.get())


if __name__ == "__main__":
    unittest.main()
