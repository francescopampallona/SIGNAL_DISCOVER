"""Station metadata follows the selected live session, without hardware access."""
import json
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from signal_discover.content import ContentResult
from signal_discover.gui import Application
from test_gui_live import record


def radio_update(frequency=100.1e6, station="RADIO 1", text="Titolo ricevuto", pi="1234"):
    return dict(state="playing", frequency_hz=frequency, demo=True, audio_channels=2,
                stereo_locked=True, stereo_blend=.8, pilot_snr_db=21.5, pilot_frequency_hz=19000.2,
                rds=dict(pi=pi, station_name=station, radio_text=text, synced=True, groups=10,
                         valid_blocks=40, dropped_blocks=0, errors=0, error="", queued_blocks=0))


class GuiRadioMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.sessions = []
        self.errors = []
        self.patch("signal_discover.content_view.AudioPlayer", return_value=Mock())
        self.run_live = self.patch("signal_discover.gui.run_live", side_effect=self.receive)
        self.patch("signal_discover.backend.capture", side_effect=AssertionError("No hardware in metadata tests"))
        self.patch("signal_discover.gui.inspect_content",
                   side_effect=lambda entry, stop: ContentResult(entry.analysis.frequency_hz, demo=True))
        self.patch("signal_discover.gui.messagebox.showerror", side_effect=lambda *a, **kw: self.errors.append(a))
        try:
            self.app = Application(demo=True, settings_path=Path(self.temporary.name) / "settings.json")
        except tk.TclError as exc:
            self.skipTest(f"Display Tk non disponibile: {exc}")
        self.app.withdraw()
        self.app.update_idletasks()
        self.app.report_callback_exception = lambda *args: self.errors.append(args)
        self.addCleanup(self.cleanup_app)

    def patch(self, target, **kwargs):
        patcher = patch(target, **kwargs)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def cleanup_app(self):
        self.app.stop_event.set()
        self.app.live_stop_event.set()
        for session in self.sessions:
            session.stop.set()
        if self.app.worker:
            self.app.worker.join(timeout=4)
            self.assertFalse(self.app.worker.is_alive())
        self.app.update_idletasks()
        self.app.destroy()

    def receive(self, config, family, stop, on_update, volume):
        session = SimpleNamespace(config=config, stop=stop, update=on_update,
                                  final=dict(frequency_hz=config.frequency_hz))
        self.sessions.append(session)
        if not stop.wait(4):
            raise AssertionError("Simulated live session did not stop")
        return dict(session.final, state="stopped")

    def pump_until(self, predicate, timeout=4):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.update()
            time.sleep(.005)
        self.app.update()
        self.assertTrue(predicate(), "Metadata GUI event did not complete")
        self.assertEqual(self.errors, [])

    def prepare(self, entry=None):
        entry = entry or record()
        self.app.analysis_record = entry
        self.app.analysis_result = entry.analysis
        self.app.last_capture_config = entry.capture_config
        self.app.analysis_demo = True
        self.app.content_key = id(entry)
        self.app._update_live_available()
        return entry

    def start(self):
        count = len(self.sessions)
        self.app.content_panel.live_start_button.invoke()
        self.pump_until(lambda: len(self.sessions) == count + 1)
        return self.sessions[-1]

    def emit(self, session, update):
        session.final = update
        session.update(update)
        self.pump_until(lambda: self.app.events.empty())

    def stop(self):
        self.app.content_panel.live_stop_button.invoke()
        self.pump_until(lambda: self.app.busy is None)

    def test_only_matching_token_and_selected_record_accept_metadata(self):
        selected = self.prepare()
        session = self.start()
        update = radio_update()
        self.app.events.put(("live_update", (self.app.live_token - 1, update)))
        self.pump_until(lambda: self.app.events.empty())
        self.assertEqual(self.app.radio_metadata, {})
        self.app.analysis_record = record(101e6)
        self.emit(session, update)
        self.assertEqual(self.app.radio_metadata, {})
        self.assertNotIn("RADIO 1", self.app.content_panel.station_name.get())
        self.app.analysis_record = selected
        self.emit(session, update)
        self.assertEqual(self.app.radio_metadata["rds"]["station_name"], "RADIO 1")
        self.assertEqual(self.app.content_panel.station_name.get(), "Nome stazione: RADIO 1")
        self.assertEqual(self.app.content_panel.stereo_status.get(), "Stereo")
        self.stop()

    def test_switching_frequency_clears_station_and_old_finish_does_not_restore_it(self):
        first, second = record(100.1e6), record(101.2e6)
        self.app._add_classified(first)
        self.app._add_classified(second)
        self.app.table.selection_set("0")
        self.pump_until(lambda: self.app.analysis_record is first and self.app.busy is None)
        session = self.start()
        self.emit(session, radio_update())
        self.app.table.selection_set("1")
        self.pump_until(lambda: self.app.analysis_record is second and self.app.busy is None)
        self.assertTrue(session.stop.is_set())
        self.assertEqual(self.app.radio_metadata, {})
        self.assertNotIn("RADIO 1", self.app.content_panel.station_name.get())
        self.assertNotIn("Titolo ricevuto", self.app.content_panel.radio_text.get("1.0", "end"))
        self.assertEqual(self.app.content_panel.radio_pi.get(), "PI: —")
        self.run_live.assert_called_once()

    def test_new_live_clears_old_data_and_old_token_cannot_repopulate(self):
        self.prepare()
        first = self.start()
        self.emit(first, radio_update(station="OLD", text="Old text"))
        old_token = self.app.live_token
        self.stop()
        self.assertIn("OLD", self.app.content_panel.station_name.get())
        second = self.start()
        self.assertEqual(self.app.radio_metadata, {})
        self.assertEqual(self.app.content_panel.station_name.get(), "Nome stazione: in attesa RDS")
        self.app.events.put(("live_update", (old_token, radio_update(station="STALE"))))
        self.app.events.put(("live_finished", (old_token, radio_update(station="STALE"), "")))
        self.pump_until(lambda: self.app.events.empty())
        self.assertEqual(self.app.radio_metadata, {})
        self.assertEqual(self.app.live_state, "pending")
        self.emit(second, radio_update(station="NEW", text="New text", pi="5678"))
        self.assertEqual(self.app.content_panel.station_name.get(), "Nome stazione: NEW")
        self.assertEqual(self.app.content_panel.radio_pi.get(), "PI: 5678")
        self.stop()

    def test_stop_keeps_last_metadata_and_preview_retry_preserves_same_frequency(self):
        entry = self.prepare()
        session = self.start()
        self.emit(session, radio_update())
        self.stop()
        self.assertEqual(self.app.content_panel.radio_metadata_status.get(), "Ultimi dati ricevuti")
        self.assertEqual(self.app.content_panel.station_name.get(), "Nome stazione: RADIO 1")
        saved = dict(self.app.radio_metadata)
        self.app._request_content(entry, force=True)
        self.pump_until(lambda: self.app.busy is None)
        self.assertEqual(self.app.radio_metadata, saved)
        self.assertEqual(self.app.content_panel.radio_text.get("1.0", "end-1c"), "RadioText: Titolo ricevuto")
        self.run_live.assert_called_once()

    def test_new_pi_with_empty_ps_rt_removes_old_strings(self):
        self.prepare()
        session = self.start()
        self.emit(session, radio_update())
        self.emit(session, radio_update(station=None, text=None, pi="ABCD"))
        self.assertIsNone(self.app.radio_metadata["rds"]["station_name"])
        self.assertIsNone(self.app.radio_metadata["rds"]["radio_text"])
        self.assertEqual(self.app.content_panel.station_name.get(), "Nome stazione: in attesa RDS")
        self.assertEqual(self.app.content_panel.radio_text.get("1.0", "end-1c"), "RadioText: in attesa RDS")
        self.assertEqual(self.app.content_panel.radio_pi.get(), "PI: ABCD")
        self.stop()

    def test_json_exports_exact_radio_fields_without_iq_audio_or_work_buffers(self):
        self.prepare()
        session = self.start()
        update = radio_update()
        update.update(raw_iq=np.ones(100, np.complex64), audio_samples=np.ones((100, 2)),
                      mpx=np.ones(100), message="Transient status", underruns=0)
        self.emit(session, update)
        expected = {"frequency_hz", "audio_channels", "stereo_locked", "stereo_blend", "pilot_snr_db",
                    "pilot_frequency_hz", "rds", "source", "received_at"}
        self.assertEqual(set(self.app.radio_metadata), expected)
        destination = Path(self.temporary.name) / "radio.json"
        with patch("signal_discover.gui.filedialog.asksaveasfilename", return_value=str(destination)):
            self.app.save_json()
        report = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(set(report["radio"]), expected)
        self.assertEqual(report["radio"]["rds"], update["rds"])
        self.assertEqual(report["radio"]["source"], "demo")
        self.assertTrue(report["radio"]["received_at"])
        self.assertEqual(report["radio"], self.app.radio_metadata)
        serialized = destination.read_text(encoding="utf-8")
        for name in ("raw_iq", "audio_samples", "mpx", "Transient status"):
            self.assertNotIn(name, serialized)
        self.stop()


if __name__ == "__main__":
    unittest.main()
