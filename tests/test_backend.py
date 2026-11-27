import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from signal_discover import backend
from signal_discover.models import CaptureConfig, ScanConfig


class BackendTests(unittest.TestCase):
    def test_no_hardware_is_an_error_even_with_zero_exit_code(self):
        process = backend.subprocess.CompletedProcess(["hackrf_info"], 0, "No HackRF boards found.\n", "")
        with patch.object(backend, "find_tool", return_value="hackrf_info"), patch.object(
            backend.subprocess, "run", return_value=process,
        ), self.assertRaisesRegex(RuntimeError, "No HackRF boards found"):
            backend.check_device()

    def test_csv_uses_bin_centres_and_ignores_invalid_values(self):
        row = backend.parse_sweep_line("2026-11-27, 10:00:01, 100000000, 100400000, 100000, 20, -90, -40, nan, -80")
        np.testing.assert_allclose(row[0], [100050000, 100150000, 100350000])
        np.testing.assert_allclose(row[1], [-90, -40, -80])
        self.assertEqual(row[2], 100000)
        self.assertIsNone(backend.parse_sweep_line("call hackrf_set_sample_rate(20000000)"))
        self.assertIsNone(backend.parse_sweep_line("date,time,0,100,-1,20,-50"))

    def test_detection_merges_row_boundary_and_respects_frequency_gaps(self):
        frequencies = np.arange(1000) * 100000.0 + 50000
        powers = np.full(1000, -90.0)
        powers[48:53] = [-65, -50, -40, -50, -65]
        signals = backend.detect_signals(frequencies[::-1], powers[::-1], 100000, 10)
        self.assertEqual(len(signals), 1)
        self.assertAlmostEqual(signals[0].frequency_hz, 5050000)
        self.assertEqual(signals[0].bandwidth_hz, 500000)
        self.assertEqual(signals[0].snr_db, 50)
        # Adjacent positions in an array must not bridge a missing RF interval.
        mask = np.arange(1000) != 50
        signals = backend.detect_signals(frequencies[mask], powers[mask], 100000, 10)
        self.assertEqual(len(signals), 2)

    def test_noise_does_not_make_candidates_and_broad_signal_survives(self):
        rng = np.random.default_rng(12)
        frequencies = np.arange(1000) * 100000.0
        powers = rng.normal(-90, 1, 1000)
        self.assertEqual(backend.detect_signals(frequencies, powers, 100000, 10), [])
        powers[140:300] += 22
        detected = backend.detect_signals(frequencies, powers, 100000, 10)
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0].bandwidth_hz, 16000000)

    def test_demo_passes_count_hits_once_and_filter_persistence(self):
        config = ScanConfig(start_mhz=90, end_mhz=110, sweeps=3, min_hits=3, demo=True)
        updates = []
        with patch.object(backend, "_demo_pass", wraps=backend._demo_pass):
            result = backend.scan(config, threading.Event(), updates.append)
        self.assertEqual(result.completed_sweeps, 3)
        self.assertTrue(result.demo)
        self.assertEqual(len(result.signals), 2)
        self.assertEqual([item.hits for item in result.signals], [3, 3])
        self.assertTrue(all(0 <= item.progress <= 1 for item in updates))
        self.assertEqual(updates[-1].progress, 1)
        # Snapshots must stay frozen while tracks acquire further observations.
        first = next(item.result for item in updates if item.result is not None)
        self.assertEqual(first.signals, [])

    def test_cancelled_scan_preserves_completed_passes(self):
        stop = threading.Event()
        updates = []

        def update(event):
            updates.append(event)
            if event.result is not None:
                stop.set()

        result = backend.scan(ScanConfig(start_mhz=90, end_mhz=110, sweeps=3, demo=True), stop, update)
        self.assertEqual(result.completed_sweeps, 1)
        self.assertEqual(len(result.signals), 2)
        self.assertEqual([item.hits for item in result.signals], [1, 1])

    def test_am_presets_discover_synthetic_am_with_narrow_bins(self):
        from signal_discover.discovery import discover

        for start, end, nominal in ((1., 1.6065, 1_200_000),
                                     (5.9, 6.2, 6_050_000), (9.4, 9.9, 9_650_000)):
            with self.subTest(start=start), patch.object(backend.subprocess, "Popen") as popen:
                config = ScanConfig(start_mhz=start, end_mhz=end, bin_width_hz=3000,
                                    sweeps=1, min_hits=1, demo=True)
                result = discover(config, CaptureConfig(start * 1e6), threading.Event(), lambda _: None)
            popen.assert_not_called()
            self.assertIsNone(result.error)
            self.assertTrue(result.scan.demo)
            self.assertEqual(result.scan.completed_sweeps, 1)
            self.assertEqual(result.attempted, 1)
            self.assertEqual(len(result.signals), 1)
            record = result.signals[0]
            self.assertEqual(record.modulation_family, "AM")
            self.assertTrue(record.capture_config.demo)
            self.assertAlmostEqual(record.analysis.frequency_hz, nominal, delta=3000)

    def test_cancelled_before_start_never_opens_hardware(self):
        stop = threading.Event()
        stop.set()
        with patch.object(backend.subprocess, "Popen") as popen:
            result = backend.scan(ScanConfig(), stop, lambda _: None)
            self.assertEqual(result.completed_sweeps, 0)
            with self.assertRaises(backend.CancelledError):
                backend.capture(CaptureConfig(100100000), stop)
            popen.assert_not_called()

    def test_hardware_rows_sort_and_clamp_rounded_frequency_edges(self):
        class Process:
            def __init__(self):
                self.stdout = io.StringIO(
                    "2026-11-27,10:01:01,2000000,3000000,500000,20,-60,-80\n"
                    "2026-11-27,10:01:02,1000000,2000000,500000,20,-90,-40\n"
                    "2026-11-27,10:01:03,3000000,4000000,500000,20,-10,-20\n"
                )
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        with patch.object(backend, "find_tool", return_value="hackrf_sweep"), patch.object(
            backend.subprocess, "Popen", return_value=Process()
        ) as popen:
            f, p, width = backend._hardware_pass(
                ScanConfig(start_mhz=1, end_mhz=3, bin_width_hz=500000), threading.Event(), lambda _: None,
            )
        np.testing.assert_allclose(f, [1250000, 1750000, 2250000, 2750000])
        np.testing.assert_allclose(p, [-90, -40, -60, -80])
        command = popen.call_args.args[0]
        self.assertEqual(command[command.index("-f") + 1], "1:3")
        self.assertEqual(command[command.index("-a") + 1], "0")
        self.assertEqual(command[command.index("-p") + 1], "0")
        self.assertIn("-1", command)
        self.assertNotIn("shell", popen.call_args.kwargs)

    def test_fractional_sweep_encloses_cli_range_and_keeps_exact_bin_centres(self):
        class Process:
            returncode = 0

            def __init__(self, low, high, width):
                values = ",".join(["-90"] * int((high - low) / width))
                self.stdout = io.StringIO(f"2026-11-27,10:01:01,{low},{high},{width},20,{values}\n")

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        for start, end, low, high, width, expected in (
                (1., 1.6065, 1000000, 2000000, 2500, "1:2"),
                (5.9, 6.2, 5000000, 7000000, 2500, "5:7")):
            with self.subTest(start=start, end=end), patch.object(backend, "find_tool", return_value="hackrf_sweep"), \
                    patch.object(backend.subprocess, "Popen", return_value=Process(low, high, width)) as popen:
                config = ScanConfig(start_mhz=start, end_mhz=end, bin_width_hz=width)
                config.validate()
                f, p, actual_width = backend._hardware_pass(config, threading.Event(), lambda _: None)
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("-f") + 1], expected)
            self.assertTrue(np.all((f >= start * 1e6) & (f < end * 1e6)))
            expected_bins = np.arange(low + width / 2, high, width)
            expected_bins = expected_bins[(expected_bins >= start * 1e6) & (expected_bins < end * 1e6)]
            np.testing.assert_array_equal(f, expected_bins)
            self.assertEqual(len(p), len(f))
            self.assertEqual(actual_width, width)

    def test_scan_bounds_accept_fractional_mhz_and_reject_nonfinite_or_outside_range(self):
        ScanConfig(start_mhz=1., end_mhz=1.6065).validate()
        ScanConfig(start_mhz=5999.5, end_mhz=6000).validate()
        for start, end in ((.999, 1.6065), (1, float("nan")), (float("nan"), 2),
                           (1, float("inf")), (1.6065, 1.6065), (1.7, 1.6065), (5999.5, 6000.1)):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "Intervallo"):
                ScanConfig(start_mhz=start, end_mhz=end).validate()

    def test_capture_decodes_signed_iq_and_cleans_temporary_file(self):
        paths = []
        commands = []

        class Process:
            returncode = 0

            def poll(self):
                return 0

        def start(command, **kwargs):
            commands.append(command)
            path = Path(command[command.index("-r") + 1])
            paths.append(path)
            count = int(command[command.index("-n") + 1])
            data = np.tile(np.array([64, -32], dtype=np.int8), count)
            data.tofile(path)
            return Process()

        config = CaptureConfig(100100000, duration_s=0.05)
        with patch.object(backend, "find_tool", return_value="hackrf_transfer"), patch.object(
            backend.subprocess, "Popen", side_effect=start,
        ):
            result = backend.capture(config, threading.Event())
        np.testing.assert_allclose(result.samples[:4], [0.5 - 0.25j] * 4)
        self.assertEqual(len(result.samples), 400000)
        self.assertEqual(result.center_hz, 102100000)
        self.assertEqual(result.requested_hz, 100100000)
        self.assertFalse(paths[0].exists())
        self.assertNotIn("-t", commands[0])

    def test_missing_sweep_rows_are_not_reported_as_complete(self):
        class Process:
            returncode = 0

            def __init__(self):
                self.stdout = io.StringIO("2026-11-27,10:01:01,1000000,2000000,500000,20,-90,-40\n")

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        with patch.object(backend, "find_tool", return_value="hackrf_sweep"), patch.object(
            backend.subprocess, "Popen", return_value=Process(),
        ), self.assertRaisesRegex(RuntimeError, "Scansione incompleta"):
            backend._hardware_pass(ScanConfig(start_mhz=1, end_mhz=3), threading.Event(), lambda _: None)

    def test_long_demo_capture_is_capped_and_disclosed(self):
        result = backend.capture(CaptureConfig(100100000, sample_rate=20000000, duration_s=2, demo=True), threading.Event())
        self.assertEqual(len(result.samples), 4000000)
        self.assertTrue(any("limitare la memoria" in note for note in result.notes))

    def test_short_capture_is_rejected_and_process_is_cleaned(self):
        class Process:
            returncode = 0

            def poll(self):
                return 0

        def start(command, **kwargs):
            Path(command[command.index("-r") + 1]).write_bytes(b"\x00\x01")
            return Process()

        with patch.object(backend, "find_tool", return_value="hackrf_transfer"), patch.object(
            backend.subprocess, "Popen", side_effect=start,
        ), self.assertRaisesRegex(RuntimeError, "incompleta"):
            backend.capture(CaptureConfig(100100000, duration_s=0.05), threading.Event())

    def test_active_capture_cancel_terminates_process(self):
        class Process:
            returncode = None
            terminated = False

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = -1

            def wait(self, timeout=None):
                return self.returncode

        stop = threading.Event()
        process = Process()
        timer = threading.Timer(0.05, stop.set)
        timer.start()
        try:
            with patch.object(backend, "find_tool", return_value="hackrf_transfer"), patch.object(
                backend.subprocess, "Popen", return_value=process,
            ), self.assertRaises(backend.CancelledError):
                backend.capture(CaptureConfig(100100000, duration_s=0.05), stop)
        finally:
            timer.cancel()
        self.assertTrue(process.terminated)

    def test_capture_tuning_stays_within_hardware_limits(self):
        self.assertEqual(backend._capture_center(CaptureConfig(1e6)), 3e6)
        self.assertEqual(backend._capture_center(CaptureConfig(6e9)), 5.998e9)

    def test_explicit_tool_directory_does_not_fall_back_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "non trovato nella cartella"):
                backend.find_tool("hackrf_sweep", directory)


if __name__ == "__main__":
    unittest.main()
