import io
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from signal_discover import live_audio
from signal_discover.models import CaptureConfig


class FakeOutput:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.active = False
        self.starts = 0
        self.aborted = False
        self.closed = False

    def start(self):
        self.active = True
        self.starts += 1

    def abort(self):
        self.active = False
        self.aborted = True

    def close(self):
        self.active = False
        self.closed = True


class BlockingPipe:
    def __init__(self, event):
        self.event = event
        self.closed = False

    def read(self, count):
        self.event.wait(2.)
        return b""

    def close(self):
        self.closed = True
        self.event.set()


class LiveAudioTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.config = CaptureConfig(100_100_000., tools_dir="C:/tools", serial="ABC123",
                                    lna_gain=24, vga_gain=32, bandwidth_hint_hz=200_000.)
        self.streams = []
        def output(**kwargs):
            stream = FakeOutput(**kwargs)
            self.streams.append(stream)
            return stream
        self.sound = SimpleNamespace(OutputStream=Mock(side_effect=output))
        patched = patch.dict(sys.modules, {"sounddevice": self.sound})
        patched.start()
        self.addCleanup(patched.stop)
        self.finder = patch.object(live_audio.backend, "find_tool", return_value="hackrf_transfer.exe")
        self.finder.start()
        self.addCleanup(self.finder.stop)
        native = patch.object(live_audio, "_use_native", return_value=False)
        native.start()
        self.addCleanup(native.stop)
        self.events = []

    def process(self, payload=b"", blocking=False):
        closed = threading.Event()
        stdout = BlockingPipe(closed) if blocking else io.BytesIO(payload)
        process = Mock(stdout=stdout, stderr=io.BytesIO(b"HackRF status\n"))
        process.returncode = None
        process.poll.side_effect = lambda: process.returncode
        def terminate():
            process.returncode = -15
            closed.set()
        process.terminate.side_effect = terminate
        process.kill.side_effect = terminate
        process.wait.side_effect = lambda timeout=None: process.returncode
        return process

    def on_update(self, update):
        self.events.append(update)
        if update["state"] == "playing":
            self.stop.set()

    def test_single_continuous_process_and_audio_stream_stop_release_every_resource(self):
        iq = live_audio._demo_iq(0, 800_000, "FM", True, -2_000_000)
        raw = np.empty(iq.size * 2, np.int8)
        raw[0::2] = np.round(iq.real * 127).astype(np.int8)
        raw[1::2] = np.round(iq.imag * 127).astype(np.int8)
        process = self.process(raw.tobytes())
        with patch.object(live_audio.subprocess, "Popen", return_value=process) as popen:
            result = live_audio.run_live(self.config, "FM", self.stop, self.on_update, lambda: .3)
        popen.assert_called_once()
        command = popen.call_args.args[0]
        self.assertEqual(command[command.index("-r") + 1], "-")
        self.assertNotIn("-n", command)
        self.assertNotIn("-t", command)
        self.assertEqual(command[command.index("-s") + 1], "8000000")
        self.assertEqual(command[command.index("-f") + 1], "102100000")
        self.assertEqual(command[command.index("-d") + 1], "ABC123")
        self.assertEqual(command[command.index("-l") + 1], "24")
        self.assertEqual(command[command.index("-g") + 1], "32")
        self.assertEqual(command[command.index("-a") + 1], "0")
        self.assertEqual(command[command.index("-p") + 1], "0")
        self.assertEqual(popen.call_args.kwargs["bufsize"], 0)
        self.assertTrue(result["cancelled"])
        self.assertEqual((result["state"], result["error"]), ("stopped", ""))
        self.assertEqual(result["iq_samples"], 800_000)
        self.assertEqual(result["audio_frames"], 4800)
        self.assertEqual(len(self.streams), 1)
        self.assertEqual(self.streams[0].starts, 1)
        self.assertEqual(self.streams[0].options["channels"], 2)
        self.assertEqual(result["audio_channels"], 2)
        self.assertIn("stereo_locked", result)
        self.assertEqual(result["rds"]["errors"], 0)
        self.assertTrue(self.streams[0].aborted and self.streams[0].closed)
        self.assertTrue(process.stdout.closed and process.stderr.closed)
        process.terminate.assert_called_once()
        self.assertEqual([item["state"] for item in self.events], ["starting", "playing", "stopped"])

    def test_demo_generates_continuously_and_never_launches_radio(self):
        self.config.demo = True
        with patch.object(live_audio.subprocess, "Popen") as popen:
            result = live_audio.run_live(self.config, "AM", self.stop, self.on_update, lambda: .25)
        popen.assert_not_called()
        self.assertTrue(result["demo"] and result["cancelled"])
        self.assertGreaterEqual(result["audio_frames"], 4800)
        self.assertEqual(self.streams[0].starts, 1)
        self.assertEqual(self.streams[0].options["channels"], 1)
        self.assertNotIn("rds", result)

    def test_rds_worker_receives_mpx_and_closes_with_last_metadata(self):
        self.config.demo = True
        worker = Mock()
        worker.snapshot.return_value = {"pi": "1234", "station_name": "TEST FM", "radio_text": "Messaggio"}
        with patch.object(live_audio, "RDSWorker", return_value=worker) as create:
            result = live_audio.run_live(self.config, "FM", self.stop, self.on_update, lambda: .25)
        create.assert_called_once_with(sample_rate=400000)
        worker.close.assert_called_once()
        self.assertGreater(worker.feed.call_count, 0)
        mpx = worker.feed.call_args.args[0]
        self.assertEqual(mpx.ndim, 1)
        self.assertEqual(len(mpx), 10000)
        self.assertEqual(result["rds"]["station_name"], "TEST FM")
        self.assertEqual(self.events[-1]["rds"]["radio_text"], "Messaggio")

    def test_cancel_blocked_read_finishes_under_one_second(self):
        process = self.process(blocking=True)
        timer = threading.Timer(.05, self.stop.set)
        timer.start()
        started = time.monotonic()
        with patch.object(live_audio.subprocess, "Popen", return_value=process):
            result = live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        timer.join()
        self.assertLess(time.monotonic() - started, 1.)
        self.assertTrue(result["cancelled"])
        process.terminate.assert_called_once()
        self.assertTrue(self.streams[0].closed)

    def test_watchdog_releases_stalled_receiver_and_reports_error(self):
        process = self.process(blocking=True)
        with patch.object(live_audio.subprocess, "Popen", return_value=process), \
                patch.object(live_audio, "WATCHDOG_SECONDS", .05):
            with self.assertRaisesRegex(RuntimeError, "Nessun flusso IQ"):
                live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        self.assertEqual(self.events[-1]["state"], "error")
        self.assertTrue(self.streams[0].closed)
        process.terminate.assert_called_once()

    def test_unexpected_eof_is_an_error_with_diagnostics(self):
        process = self.process()
        with patch.object(live_audio.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "Ricezione HackRF terminata"):
                live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        self.assertEqual(self.events[-1]["state"], "error")
        self.assertIn("HackRF status", self.events[-1]["stderr"])
        self.assertTrue(self.streams[0].closed)

    def test_audio_initialization_failure_does_not_open_receiver(self):
        self.sound.OutputStream.side_effect = RuntimeError("Nessuna scheda audio")
        with patch.object(live_audio.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "Nessuna scheda audio"):
                live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        popen.assert_not_called()
        self.assertEqual(self.events[-1]["state"], "error")

    def test_cancel_before_start_opens_no_device(self):
        self.stop.set()
        with patch.object(live_audio.subprocess, "Popen") as popen:
            result = live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        popen.assert_not_called()
        self.sound.OutputStream.assert_not_called()
        self.assertTrue(result["cancelled"])
        self.assertEqual(self.events[-1]["state"], "stopped")

    def test_unsupported_family_fails_before_opening_audio_or_radio(self):
        with patch.object(live_audio.subprocess, "Popen") as popen:
            with self.assertRaises(ValueError):
                live_audio.run_live(self.config, "FSK", self.stop, self.events.append, lambda: .25)
        popen.assert_not_called()
        self.sound.OutputStream.assert_not_called()

    def test_fractional_frequency_is_rounded_to_hardware_hertz(self):
        self.config.frequency_hz += .45
        self.stop.set()
        result = live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        self.assertEqual(result["frequency_hz"], 100_100_000.)
        self.assertEqual(self.config.frequency_hz, 100_100_000.45)

    def test_partial_pipe_reads_are_reassembled_without_losing_iq_alignment(self):
        class PartialRead(io.BytesIO):
            def read(self, count):
                return super().read(min(count, 1111))
        process = self.process()
        process.stdout = PartialRead(bytes((15, 23)) * 800_000)
        with patch.object(live_audio.subprocess, "Popen", return_value=process):
            result = live_audio.run_live(self.config, "FM", self.stop, self.on_update, lambda: .25)
        self.assertEqual(result["iq_samples"], 800_000)
        self.assertEqual(result["dropped_blocks"], 0)

    def test_backlog_and_stderr_storage_stay_bounded(self):
        process = self.process(bytes(400_000) * 30)
        process.stderr = io.BytesIO(b"x" * 20_000)
        def slow_dsp(*args):
            time.sleep(.02)
            return np.zeros((4800, 2), np.float32)
        with patch.object(live_audio.subprocess, "Popen", return_value=process), \
                patch.object(live_audio, "IQ_QUEUE_BLOCKS", 1), \
                patch.object(live_audio.StreamingDemodulator, "process", side_effect=slow_dsp):
            result = live_audio.run_live(self.config, "FM", self.stop, self.on_update, lambda: .25)
        self.assertGreater(result["dropped_blocks"], 0)
        self.assertLessEqual(len(result["stderr"]), 8192)
        self.assertEqual(len(self.streams), 1)

    def test_audio_cleanup_failure_still_releases_radio_and_pipe_resources(self):
        process = self.process(blocking=True)
        def update(event):
            self.events.append(event)
            if self.streams:
                self.streams[0].abort = Mock(side_effect=RuntimeError("Errore audio"))
        timer = threading.Timer(.05, self.stop.set)
        timer.start()
        def level():
            self.streams[0].abort = Mock(side_effect=RuntimeError("Errore audio"))
            return .25
        with patch.object(live_audio.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "Arresto audio"):
                live_audio.run_live(self.config, "FM", self.stop, update, level)
        timer.join()
        process.terminate.assert_called_once()
        self.assertTrue(process.stdout.closed and process.stderr.closed)
        self.assertTrue(self.streams[0].closed)

    def test_windows_native_callback_preserves_binary_iq_and_closes_once(self):
        class Native:
            def __init__(self, config, callback):
                self.config = config
                self.callback = callback
                self.error = ""
                self.is_streaming = False
                self.closes = 0
            def start(self):
                self.is_streaming = True
                for _ in range(4):
                    self.callback(bytes((10, 13)) * 200_000)
            def close(self):
                self.is_streaming = False
                self.closes += 1
        created = []
        def create(*args):
            native = Native(*args)
            created.append(native)
            return native
        with patch.object(live_audio, "_use_native", return_value=True), \
                patch.object(live_audio, "_native_receiver", side_effect=create), \
                patch.object(live_audio.subprocess, "Popen") as popen:
            result = live_audio.run_live(self.config, "FM", self.stop, self.on_update, lambda: .25)
        popen.assert_not_called()
        self.assertEqual(result["transport"], "libhackrf")
        self.assertEqual(result["iq_samples"], 800_000)
        self.assertEqual(created[0].config.frequency_hz, self.config.frequency_hz)
        self.assertEqual(created[0].closes, 1)
        self.assertTrue(self.streams[0].closed)

    def test_native_cleanup_reported_error_is_not_treated_as_successful_stop(self):
        native = SimpleNamespace(error="", is_streaming=True, close=Mock(), start=self.stop.set)
        def close():
            native.error = "hackrf_stop_rx: errore USB (-1000)"
        native.close.side_effect = close
        with patch.object(live_audio, "_use_native", return_value=True), \
                patch.object(live_audio, "_native_receiver", return_value=native):
            with self.assertRaisesRegex(RuntimeError, "hackrf_stop_rx"):
                live_audio.run_live(self.config, "FM", self.stop, self.events.append, lambda: .25)
        native.close.assert_called_once()
        self.assertEqual(self.events[-1]["state"], "error")
        self.assertEqual(self.events[-1]["error"], native.error)
        self.assertTrue(self.streams[0].aborted and self.streams[0].closed)


if __name__ == "__main__":
    unittest.main()
