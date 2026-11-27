"""Exercise the real FFmpeg transport decoder without speakers or RF hardware."""
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from signal_discover.digital_media import TSPlayer, find_ffmpeg
from signal_discover.backend import _process_options


class ClockedOutput:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.stop = threading.Event()
        self.thread = None
        self.nonzero = False
        self.closed = False

    def start(self):
        def consume():
            block = np.zeros((480, 2), np.float32)
            while not self.stop.wait(.01):
                self.options["callback"](block, 480, None, None)
                self.nonzero |= bool(np.max(np.abs(block)) > .001)
        self.thread = threading.Thread(target=consume, daemon=True)
        self.thread.start()

    def abort(self):
        self.stop.set()
        if self.thread:
            self.thread.join(1)

    def close(self):
        self.closed = True


class DigitalMediaTests(unittest.TestCase):
    def test_real_transport_demux_yields_video_and_nonzero_stereo_audio_then_releases(self):
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ts"
            command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                       "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25",
                       "-f", "lavfi", "-i", "sine=frequency=997:sample_rate=48000",
                       "-t", "7", "-c:v", "mpeg2video", "-q:v", "8", "-c:a", "mp2",
                       "-b:a", "128k", "-program", "program_num=101:st=0:st=1", "-f", "mpegts", str(path)]
            subprocess.run(command, check=True, capture_output=True, timeout=15, **_process_options())
            outputs, frames = [], []
            def output(**kwargs):
                stream = ClockedOutput(**kwargs)
                outputs.append(stream)
                return stream
            player = TSPlayer(101, "video", lambda frame: frames.append(frame.shape), lambda: .2)
            with patch.dict(sys.modules, {"sounddevice": SimpleNamespace(OutputStream=output)}):
                try:
                    player.start()
                    player.feed(path.read_bytes())
                    deadline = time.monotonic() + 8
                    while time.monotonic() < deadline:
                        stats = player.snapshot()
                        if stats["played_frames"] >= 4800 and len(frames) >= 2:
                            break
                        if stats["media_error"]:
                            self.fail(stats["media_error"])
                        time.sleep(.05)
                    self.assertGreaterEqual(stats["played_frames"], 4800, player.tail)
                    self.assertTrue(outputs[0].nonzero)
                    self.assertGreaterEqual(len(frames), 2)
                    self.assertEqual(frames[0], (360, 640, 3))
                    self.assertEqual(stats["ts_dropped_bytes"], 0)
                    self.assertEqual(outputs[0].options["channels"], 2)
                finally:
                    player.close()
            self.assertTrue(outputs[0].closed)
            self.assertIsNotNone(player.process.poll())
            self.assertTrue(all(not thread.is_alive() for thread in player.threads))
            player.close()  # Idempotent cleanup after an interrupted stream.

    def test_slow_consumer_is_bounded_and_reports_dropped_transport(self):
        player = TSPlayer(1, "audio", lambda frame: None, lambda: .2)
        player.feed(b"x" * (20 * 1024 * 1024))
        self.assertEqual(player.packets.qsize(), 256)
        self.assertEqual(player.dropped_bytes, 4 * 1024 * 1024)
        self.assertIn("persi", player.snapshot()["media_error"])
        player.close()


if __name__ == "__main__":
    unittest.main()
