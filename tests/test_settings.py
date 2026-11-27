import json
from pathlib import Path
import tempfile
import unittest

from signal_discover.settings import DEFAULTS, equivalent_setting, load_settings, patch_settings, save_settings


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "receiver.json"

    def test_connection_and_numeric_values_survive_reload_but_demo_does_not(self):
        values = dict(DEFAULTS, tools_dir="C:/radio tools/bin", serial="000000001234abcd",
                      start_mhz="88", end_mhz="108", lna_gain="24", sample_rate="12.5",
                      demo=True, unknown="discard")
        save_settings(values, self.path)
        stored = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertNotIn("demo", stored)
        self.assertNotIn("unknown", stored)
        loaded, warning = load_settings(self.path)
        self.assertEqual(warning, "")
        self.assertEqual(loaded["serial"], "000000001234abcd")
        self.assertEqual(loaded["sample_rate"], 12.5)
        self.assertEqual(loaded["lna_gain"], 24)
        self.assertEqual(loaded["tools_dir"], "C:/radio tools/bin")

    def test_bad_file_falls_back_without_overwriting_it(self):
        self.path.write_text("{ broken JSON", encoding="utf-8")
        loaded, warning = load_settings(self.path)
        self.assertEqual(loaded, DEFAULTS)
        self.assertIn("non leggibile", warning)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "{ broken JSON")

    def test_fractional_mhz_bounds_survive_save_merge_and_reload(self):
        saved = dict(DEFAULTS, start_mhz="1.0", end_mhz="1.6065", bin_khz=3)
        save_settings(saved, self.path)
        baseline, warning = load_settings(self.path)
        self.assertEqual(warning, "")
        self.assertEqual((baseline["start_mhz"], baseline["end_mhz"]), (1, 1.6065))
        self.assertTrue(equivalent_setting("end_mhz", "1.606500", 1.6065))
        merged = patch_settings(dict(baseline, start_mhz="5.9", end_mhz="6.2"), baseline, self.path)
        loaded, warning = load_settings(self.path)
        self.assertEqual(warning, "")
        self.assertEqual(loaded, merged)
        self.assertEqual((loaded["start_mhz"], loaded["end_mhz"]), (5.9, 6.2))

    def test_invalid_fractional_bounds_cannot_overwrite_saved_range(self):
        save_settings(dict(DEFAULTS, start_mhz=1, end_mhz=1.6065), self.path)
        previous = self.path.read_bytes()
        for start, end in ((.999, 1.6065), (1, float("nan")), (float("inf"), 6000),
                           (1.6065, 1.6065), (1.7, 1.6065), (5999.5, 6000.1)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                save_settings(dict(DEFAULTS, start_mhz=start, end_mhz=end), self.path)
            self.assertEqual(self.path.read_bytes(), previous)
        save_settings(dict(DEFAULTS, start_mhz=5999.5, end_mhz=6000), self.path)
        self.assertEqual(load_settings(self.path)[0]["start_mhz"], 5999.5)

    def test_invalid_fields_do_not_discard_valid_device_settings(self):
        self.path.write_text(json.dumps({"tools_dir": "D:/SDR", "lna_gain": 15,
                                         "threshold_db": float("nan"), "sweeps": True,
                                         "start_mhz": 500, "end_mhz": 100,
                                         "serial": "bad-serial"}), encoding="utf-8")
        loaded, warning = load_settings(self.path)
        self.assertEqual(loaded["tools_dir"], "D:/SDR")
        for key in ("lna_gain", "threshold_db", "sweeps", "serial", "start_mhz", "end_mhz"):
            self.assertEqual(loaded[key], DEFAULTS[key])
            self.assertIn(key, warning)

    def test_rejected_save_preserves_last_valid_configuration(self):
        save_settings(dict(DEFAULTS, serial="1234"), self.path)
        previous = self.path.read_bytes()
        with self.assertRaises(ValueError):
            save_settings(dict(DEFAULTS, min_hits=4, sweeps=3), self.path)
        self.assertEqual(self.path.read_bytes(), previous)

    def test_stale_window_updates_do_not_revert_other_windows_changes(self):
        first_baseline = DEFAULTS.copy()
        second_baseline = DEFAULTS.copy()
        first = dict(first_baseline, threshold_db=15, min_hits=2, start_mhz=88, end_mhz=108)
        patch_settings(first, first_baseline, self.path)
        second = {key: str(value) for key, value in second_baseline.items()}
        second.update(serial="1234", sweeps="3.0", threshold_db="10.0")
        merged = patch_settings(second, second_baseline, self.path)
        self.assertEqual(merged["threshold_db"], 15)
        self.assertEqual(merged["min_hits"], 2)
        self.assertEqual(merged["start_mhz"], 88)
        self.assertEqual(merged["end_mhz"], 108)
        self.assertEqual(merged["serial"], "1234")

    def test_partial_update_ignores_unsaved_scan_edits(self):
        save_settings(dict(DEFAULTS, threshold_db=15), self.path)
        pending = dict(DEFAULTS, threshold_db="incomplete", lna_gain="24")
        merged = patch_settings(pending, DEFAULTS, self.path, keys=("lna_gain", "serial"))
        self.assertEqual(merged["threshold_db"], 15)
        self.assertEqual(merged["lna_gain"], 24)

    def test_explicit_directory_selection_can_override_external_edit(self):
        save_settings(dict(DEFAULTS, tools_dir="D:/new/tools"), self.path)
        merged = patch_settings(DEFAULTS, DEFAULTS, self.path, keys=("tools_dir",),
                                force_keys=("tools_dir",))
        self.assertEqual(merged["tools_dir"], "")


if __name__ == "__main__":
    unittest.main()
