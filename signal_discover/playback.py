"""Nonblocking WAV playback on Windows, with a disposable local preview file."""
from pathlib import Path
import tempfile

from .audio_content import write_wav


class AudioPlayer:
    def __init__(self):
        self._directory = None
        self._winsound = None

    def play(self, preview, volume=.25):
        try:
            import winsound
        except ImportError as exc:
            raise RuntimeError("Ascolto integrato disponibile su Windows. Usa Salva WAV su questo sistema.") from exc
        self.stop()
        if self._directory is None:
            self._directory = tempfile.TemporaryDirectory(prefix="signal_discover_audio_")
        destination = Path(self._directory.name) / "preview.wav"
        write_wav(str(destination), preview, volume=volume)
        self._winsound = winsound
        winsound.PlaySound(str(destination), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

    def stop(self):
        if self._winsound is not None:
            self._winsound.PlaySound(None, 0)

    def close(self):
        try:
            self.stop()
        finally:
            self._winsound = None
            if self._directory is not None:
                self._directory.cleanup()
                self._directory = None
