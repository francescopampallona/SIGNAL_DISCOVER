"""Scan profiles must configure usable receiver ranges without changing gains."""
from pathlib import Path
import tempfile
import tkinter as tk
import unittest

from signal_discover.gui import Application
from signal_discover.scan_bands import BANDS


class ScanBandGuiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "settings.json"
        try:
            self.app = Application(demo=True, settings_path=self.path)
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.app.withdraw()
        self.app.update_idletasks()
        self.addCleanup(self.close_app, self.app)

    @staticmethod
    def close_app(app):
        app.after_cancel(app.poll_id)
        app.update_idletasks()
        app.destroy()

    def test_am_profiles_use_fractional_ranges_small_bins_and_preserve_receiver_choices(self):
        app = self.app
        app.inputs["lna_gain"].set("24")
        app.inputs["threshold_db"].set("12")
        for index, band in enumerate(BANDS):
            app._preset(index)
            config = app._scan_config()
            self.assertEqual((config.start_mhz, config.end_mhz), (band.start_mhz, band.end_mhz))
            self.assertEqual(config.bin_width_hz, int(band.bin_khz * 1000))
            self.assertEqual((config.lna_gain, config.threshold_db), (24, 12))
            self.assertEqual(app.band_selector.get(), band.name)
            if band.name.startswith("AM"):
                self.assertEqual(config.bin_width_hz, 3000)
        self.assertFalse(self.path.exists())

    def test_am_selection_survives_save_and_reopen(self):
        index = next(i for i, band in enumerate(BANDS) if "onde medie" in band.name)
        self.app._preset(index)
        self.assertTrue(self.app._save_preferences())
        second = Application(demo=True, settings_path=self.path)
        self.addCleanup(self.close_app, second)
        second.withdraw()
        second.update_idletasks()
        self.assertEqual(second.band_selector.current(), index)
        self.assertEqual(second._scan_config().end_mhz, 1.6065)
        self.assertIn("esclusa", second.band_note.get())

    def test_manual_range_updates_selector_and_rejects_unsupported_mw_frequencies(self):
        self.app.inputs["start_mhz"].set("1.1")
        self.app.inputs["end_mhz"].set("1.5")
        self.assertEqual(self.app.band_selector.get(), "Intervallo personalizzato")
        self.assertEqual(self.app._scan_config().start_mhz, 1.1)
        self.app.inputs["start_mhz"].set("0.531")
        with self.assertRaises(ValueError):
            self.app._scan_config()
        # An incomplete edit must not raise a Tk callback exception.
        self.app.inputs["start_mhz"].set("")
        self.assertEqual(self.app.band_selector.get(), "Intervallo personalizzato")


if __name__ == "__main__":
    unittest.main()
