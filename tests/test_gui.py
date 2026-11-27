"""Exercise automatic classification, cached RF detail and serial content requests."""
import json
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from signal_discover.gui import Application, compact_spectrum
from signal_discover import backend
from signal_discover.content import ContentResult, inspect_content
from signal_discover.discovery import ClassifiedSignal
from signal_discover.models import Candidate, CaptureConfig
from signal_discover.reports import export_analysis, export_csv
from signal_discover.settings import DEFAULTS, load_settings, save_settings


class PlotTests(unittest.TestCase):
    def test_reduction_preserves_narrow_peaks_and_last_bin(self):
        f = np.arange(10_003)
        p = np.full(len(f), -90.)
        p[777] = -10
        p[-1] = -8
        x, y = compact_spectrum(f, p, limit=100)
        self.assertLessEqual(len(x), 100)
        self.assertIn(777, x)
        self.assertEqual(x[-1], f[-1])
        self.assertEqual(max(y), -8)


class GuiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.settings_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.settings_temp.cleanup)
        try:
            self.app = Application(demo=True, settings_path=Path(self.settings_temp.name) / "settings.json")
        except tk.TclError as exc:
            self.skipTest(f"Display Tk non disponibile: {exc}")
        self.app.withdraw()
        self.app.update_idletasks()
        self.errors = []
        self.error_patch = patch("signal_discover.gui.messagebox.showerror",
                                 side_effect=lambda *args, **kwargs: self.errors.append(args))
        self.error_patch.start()
        self.app.report_callback_exception = lambda *args: self.errors.append(args)

    def tearDown(self):
        self.app.stop_event.set()
        if self.app.worker:
            self.app.worker.join(timeout=15)
        self.error_patch.stop()
        self.app.update_idletasks()
        self.app.destroy()

    def pump_until(self, predicate, timeout=25):
        end = time.monotonic() + timeout
        while not predicate() and time.monotonic() < end:
            self.app.update()
            time.sleep(.01)
        self.app.update()
        self.assertTrue(predicate(), "GUI worker did not complete")
        self.assertEqual(self.errors, [])

    def test_full_spectrum_select_and_export(self):
        app = self.app
        app.inputs["sweeps"].set("2")
        app.start_scan()
        self.pump_until(lambda: app.busy is None)
        self.assertEqual(app.result.completed_sweeps, 2)
        self.assertGreaterEqual(len(app.result.signals), 8)
        self.assertTrue(app.result.demo)
        self.assertEqual(app.discovery_result.attempted, len(app.result.signals))
        self.assertGreaterEqual(len(app.table_records), 4)
        self.assertLess(len(app.table_records), len(app.result.signals))
        self.assertTrue(all(record.modulation_family for record in app.table_records.values()))
        self.assertIn("modulation", app.table["columns"])
        self.assertGreaterEqual(int(app.table["height"]), 16)
        item = min(app.table_records,
                   key=lambda key: abs(app.table_records[key].analysis.frequency_hz - 100.1e6))
        with patch("signal_discover.gui.inspect_content", wraps=inspect_content) as inspect:
            app.table.selection_set(item)
            self.pump_until(lambda: app.analysis_result is not None and app.busy is None)
            inspect.assert_called_once()
            content = app.content_panel.result
            self.assertTrue(content.demo)
            self.assertFalse(content.error)
            self.assertIsNotNone(content.audio)
            app._select_candidate()
            self.assertIs(app.content_panel.result, content)
            self.assertIsNone(app.busy)
            inspect.assert_called_once()
        self.assertIn("FM", app.analysis_result.modulation)
        self.assertIs(app.analysis_result, app.table_records[item].analysis)
        self.assertEqual(app.analysis_result.encryption_status, "Indeterminabile")
        app._sort_table("modulation")
        labels = [app.table.set(row, "modulation") for row in app.table.get_children()]
        self.assertEqual(labels, sorted(labels, key=str.casefold))
        with tempfile.TemporaryDirectory() as temp:
            csv_path, json_path = Path(temp) / "signals.csv", Path(temp) / "report.json"
            export_csv(str(csv_path), app.discovery_result)
            export_analysis(str(json_path), app.analysis_result, app.analysis_demo,
                            app.last_scan_config, app.last_capture_config, content=content.summary())
            self.assertIn("demo", csv_path.read_text(encoding="utf-8-sig"))
            self.assertIn("modulation_family", csv_path.read_text(encoding="utf-8-sig"))
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["source"], "demo")
            self.assertEqual(report["capture_settings"]["sample_rate"], 8_000_000)
            self.assertNotIn("tools_dir", report["capture_settings"])
            self.assertEqual(report["content"]["source"], "demo")
            self.assertEqual(report["content"]["audio"]["sample_rate"], 48000)

    def test_click_during_auto_analysis_queues_content_between_captures(self):
        app = self.app
        app.inputs["start_mhz"].set("90")
        app.inputs["end_mhz"].set("110")
        app.inputs["sweeps"].set("1")
        gate = threading.Event()
        actual_capture = backend.capture
        calls = []
        content_calls = []

        def capture(config, stop):
            calls.append(config.frequency_hz)
            if len(calls) == 2:
                gate.wait(10)
            return actual_capture(config, stop)

        def inspect(record, stop):
            content_calls.append((record, len(calls), threading.current_thread().name))
            return ContentResult(record.analysis.frequency_hz, demo=True)

        with patch.object(backend, "capture", side_effect=capture), \
                patch("signal_discover.gui.inspect_content", side_effect=inspect):
            try:
                app.start_scan()
                self.pump_until(lambda: bool(app.table_records) and len(calls) == 2)
                app.table.selection_set(app.table.get_children()[0])
                self.pump_until(lambda: app.analysis_result is not None)
                self.assertEqual(app.busy, "discovery")
                self.assertFalse(app.stop_event.is_set())
                self.assertEqual(len(calls), 2)
                self.assertEqual(content_calls, [])
            finally:
                gate.set()
            self.pump_until(lambda: app.busy is None)
        self.assertEqual(len(app.table_records), 2)
        self.assertTrue(app.analysis_demo)
        self.assertEqual(len(content_calls), 1)
        self.assertEqual(content_calls[0][2], "signal-discover-discovery")
        self.assertIsNotNone(app.content_panel.result)

    @staticmethod
    def record(frequency=100e6):
        return ClassifiedSignal(Candidate(frequency, 200_000, -20, -60, 40),
                                SimpleNamespace(frequency_hz=frequency),
                                CaptureConfig(frequency, demo=True), "2026-11-27T00:00:00+00:00")

    def test_new_selection_does_not_display_old_content_and_cache_is_reused(self):
        app = self.app
        first, second = self.record(), self.record(101e6)
        gate, started = threading.Event(), threading.Event()
        calls = []

        def inspect(record, stop):
            calls.append(record)
            if record is first:
                started.set()
                gate.wait(10)
            return ContentResult(record.analysis.frequency_hz, demo=True)

        with patch("signal_discover.gui.inspect_content", side_effect=inspect):
            try:
                app._request_content(first)
                self.pump_until(started.is_set)
                app._request_content(second)
            finally:
                gate.set()
            self.pump_until(lambda: app.busy is None)
            self.assertEqual(calls, [first, second])
            self.assertEqual(app.content_panel.result.frequency_hz, 101e6)
            app._request_content(first)
            self.assertEqual(app.content_panel.result.frequency_hz, 100e6)
            self.assertIsNone(app.busy)
            self.assertEqual(calls, [first, second])
            app.analysis_record = first
            app._retry_content()
            self.pump_until(lambda: app.busy is None)
            self.assertEqual(calls, [first, second, first])

    def test_stop_marks_waiting_content_cancelled_and_discards_pending_requests(self):
        app = self.app
        app.analysis_record = record = self.record()
        app._launch("content", lambda stop: stop.wait(10))
        app._request_content(record)
        app.stop()
        self.pump_until(lambda: app.busy is None)
        self.assertTrue(app.content_requests.empty())
        self.assertTrue(app.content_panel.result.cancelled)
        self.assertEqual(len(app.content_cache), 0)

    def test_only_latest_queued_selection_is_acquired(self):
        app = self.app
        records = [self.record(100e6 + i * 1e6) for i in range(3)]
        gate = threading.Event()
        with patch("signal_discover.gui.inspect_content",
                   side_effect=lambda record, stop: ContentResult(record.analysis.frequency_hz, demo=True)) as inspect:
            try:
                app._launch("content", lambda stop: gate.wait(10))
                for record in records:
                    app._request_content(record)
            finally:
                gate.set()
            self.pump_until(lambda: app.busy is None)
            inspect.assert_called_once()
            self.assertIs(inspect.call_args.args[0], records[-1])
            self.assertEqual(app.content_panel.result.frequency_hz, 102e6)

    def test_external_preferences_refresh_without_losing_pending_local_edits(self):
        app = self.app
        app.inputs["threshold_db"].set("14")
        save_settings(dict(DEFAULTS, start_mhz=88, end_mhz=108, threshold_db=15,
                           tools_dir="D:/updated/tools", serial="abcd"), app.settings_path)
        self.assertTrue(app._save_preferences(keys=("tools_dir", "serial")))
        self.assertEqual(app.inputs["start_mhz"].get(), "88")
        self.assertEqual(app.inputs["tools_dir"].get(), "D:/updated/tools")
        self.assertEqual(app.inputs["serial"].get(), "abcd")
        self.assertEqual(app.inputs["threshold_db"].get(), "14")
        self.assertEqual(load_settings(app.settings_path)[0]["threshold_db"], 15)
        self.assertTrue(app._save_preferences())
        self.assertEqual(load_settings(app.settings_path)[0]["threshold_db"], 14)


if __name__ == "__main__":
    unittest.main()
