from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from signal_discover import playback
from signal_discover.audio_content import AudioPreview, write_wav


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.sound = SimpleNamespace(SND_FILENAME=1, SND_ASYNC=2, SND_NODEFAULT=4,
                                     PlaySound=Mock())
        module = patch.dict(sys.modules, {"winsound": self.sound})
        module.start()
        self.addCleanup(module.stop)
        self.player = playback.AudioPlayer()
        self.addCleanup(self.player.close)
        self.preview = AudioPreview(np.array([-.5, -.25, 0., .25, .5], np.float32),
                                    48000, "Audio FM (possibile)", "bassa", [], {})

    def read_pcm(self, path):
        with wave.open(str(path), "rb") as handle:
            self.assertEqual((handle.getnchannels(), handle.getsampwidth(), handle.getframerate()),
                             (1, 2, 48000))
            return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")

    def test_play_creates_quiet_wav_and_starts_nonblocking_filename_playback(self):
        self.player.play(self.preview)
        destination, flags = self.sound.PlaySound.call_args.args
        self.assertEqual(flags, self.sound.SND_FILENAME | self.sound.SND_ASYNC | self.sound.SND_NODEFAULT)
        self.assertTrue(Path(destination).is_file())
        pcm = self.read_pcm(destination)
        self.assertEqual(len(pcm), len(self.preview.samples))
        self.assertLessEqual(np.max(abs(pcm.astype(int))), 4096)
        self.assertGreater(np.max(abs(pcm.astype(int))), 4000)

    def test_replay_stops_previous_sound_before_replacing_wav(self):
        self.player.play(self.preview)
        first_destination = self.sound.PlaySound.call_args.args[0]
        self.sound.PlaySound.reset_mock()
        events = []
        self.sound.PlaySound.side_effect = lambda name, flags: events.append("stop" if name is None else "play")
        original_write = playback.write_wav
        def write(*args, **kwargs):
            events.append("write")
            return original_write(*args, **kwargs)
        with patch.object(playback, "write_wav", side_effect=write):
            self.player.play(self.preview, volume=.5)
        self.assertEqual(events, ["stop", "write", "play"])
        self.assertEqual(self.sound.PlaySound.call_args.args[0], first_destination)
        self.assertLessEqual(np.max(abs(self.read_pcm(first_destination).astype(int))), 8192)

    def test_stop_and_close_remove_temporary_files_after_stopping_playback(self):
        self.player.stop()
        self.sound.PlaySound.assert_not_called()
        self.player.play(self.preview)
        destination = Path(self.sound.PlaySound.call_args.args[0])
        self.player.stop()
        self.sound.PlaySound.assert_called_with(None, 0)
        self.assertTrue(destination.exists())
        self.player.close()
        self.assertFalse(destination.exists())
        self.assertFalse(destination.parent.exists())
        self.assertIsNone(self.player._directory)
        self.player.close()

    def test_exported_wav_survives_player_cleanup_and_does_not_play(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "esportazione.wav"
            write_wav(target, self.preview, volume=1.)
            self.sound.PlaySound.assert_not_called()
            self.player.play(self.preview)
            self.player.close()
            self.assertTrue(target.exists())
            self.assertLessEqual(np.max(abs(self.read_pcm(target).astype(int))), 16384)
            self.assertGreater(np.max(abs(self.read_pcm(target).astype(int))), 16000)

    def test_unavailable_windows_module_gives_export_instruction(self):
        with patch.dict(sys.modules, {"winsound": None}):
            with self.assertRaisesRegex(RuntimeError, "Salva WAV"):
                self.player.play(self.preview)
        self.assertIsNone(self.player._directory)

    def test_invalid_audio_does_not_start_playback(self):
        with self.assertRaises(ValueError):
            self.player.play(self.preview, volume=float("nan"))
        self.sound.PlaySound.assert_not_called()

    def test_close_cleans_up_even_when_windows_stop_reports_failure(self):
        self.player.play(self.preview)
        directory = Path(self.player._directory.name)
        self.sound.PlaySound.side_effect = RuntimeError("Dispositivo audio indisponibile")
        try:
            with self.assertRaises(RuntimeError):
                self.player.close()
            self.assertFalse(directory.exists())
            self.assertIsNone(self.player._directory)
        finally:
            self.sound.PlaySound.side_effect = None


if __name__ == "__main__":
    unittest.main()
