"""Bounded MPEG-TS -> FFmpeg -> Tk video frames / PortAudio stereo output.

The decoder supplies received transport packets. No Internet stream fallback is
used. Both FFmpeg input and the frame callback are bounded independently of the
duration of reception, and every process/socket is closed on Stop.
"""
from pathlib import Path
import queue
import shutil
import socket
import subprocess
import threading

import numpy as np

from .backend import _process_options
from .streaming_audio import AudioRingBuffer


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    root = Path(__file__).resolve().parent.parent
    for path in (root / "tools/ffmpeg/bin/ffmpeg.exe",
                 Path("C:/Program Files (x86)/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe")):
        if path.is_file():
            return str(path)
    raise RuntimeError("FFmpeg non disponibile: installalo oppure aggiungi ffmpeg.exe al PATH.")


class TSPlayer:
    """One transport stream, with an explicitly selected programme number."""
    width, height = 640, 360

    def __init__(self, service_id, kind, on_frame, volume):
        self.program = int(service_id)
        if not 1 <= self.program <= 65535:
            raise ValueError("Numero del programma TV non valido.")
        if kind not in ("audio", "video"):
            raise ValueError("Tipo di programma non supportato.")
        self.kind, self.on_frame, self.volume = kind, on_frame, volume
        self.stop = threading.Event()
        # About three seconds of a 40-Mbit/s multiplex during FFmpeg probing.
        self.packets = queue.Queue(maxsize=256)
        self.ring = AudioRingBuffer(capacity=48000, channels=2)
        self.process = self.stream = self.listener = self.connection = None
        self.threads = []
        self.error = ""
        self.tail = b""
        self.frames = self.bytes_received = self.dropped_bytes = 0
        self._closed = False

    def start(self):
        import sounddevice
        command = [find_ffmpeg(), "-hide_banner", "-loglevel", "warning", "-nostdin",
                   "-probesize", "4000000", "-analyzeduration", "3000000",
                   "-f", "mpegts", "-i", "pipe:0"]
        try:
            if self.kind == "video":
                self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.listener.bind(("127.0.0.1", 0))
                self.listener.listen(1)
                self.listener.settimeout(.2)
                port = self.listener.getsockname()[1]
                command += ["-map", f"0:p:{self.program}:v:0", "-an", "-vf",
                            f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2",
                            "-r", "12", "-pix_fmt", "rgb24", "-f", "rawvideo", f"tcp://127.0.0.1:{port}"]
            command += ["-map", f"0:p:{self.program}:a:0", "-vn", "-ac", "2", "-ar", "48000",
                        "-f", "f32le", "pipe:1"]
            self.stream = sounddevice.OutputStream(samplerate=48000, channels=2, dtype="float32",
                blocksize=0, latency="low", callback=self.ring.callback)
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, **_process_options())
            targets = [self._write, self._audio, self._errors]
            if self.kind == "video":
                targets.append(self._video)
            for target in targets:
                thread = threading.Thread(target=target, daemon=True, name="digital-media-" + target.__name__)
                self.threads.append(thread)
                thread.start()
            return self
        except BaseException:
            self.close()
            raise

    def feed(self, data):
        if self.stop.is_set():
            return
        self.bytes_received += len(data)
        for index in range(0, len(data), 65536):
            block = bytes(data[index:index + 65536])
            try:
                self.packets.put_nowait(block)
            except queue.Full:
                self.dropped_bytes += len(block)
                self.error = "Riproduzione digitale troppo lenta: pacchetti TV persi."

    def _write(self):
        try:
            while not self.stop.is_set():
                try:
                    block = self.packets.get(timeout=.1)
                except queue.Empty:
                    continue
                remaining = memoryview(block)
                while remaining and not self.stop.is_set():
                    count = self.process.stdin.write(remaining)
                    if not count:
                        raise OSError("Ingresso FFmpeg chiuso.")
                    remaining = remaining[count:]
        except (OSError, ValueError) as exc:
            if not self.stop.is_set():
                self.error = "Ingresso decoder multimediale: " + str(exc)

    def _audio(self):
        pending = b""
        started = False
        try:
            while not self.stop.is_set():
                data = self.process.stdout.read(16384)
                if not data:
                    break
                data = pending + data
                count = len(data) // 8 * 8
                pending = data[count:]
                if count:
                    self.ring.volume = max(0., min(1., float(self.volume())))
                    self.ring.write(np.frombuffer(data[:count], np.float32).reshape(-1, 2))
                    if not started and self.ring.available >= 4800:
                        self.stream.start()
                        started = True
                    # Keep file/probe bursts from racing far ahead of the audio clock.
                    while self.ring.available > 36000 and not self.stop.wait(.02):
                        pass
        except Exception as exc:
            if not self.stop.is_set():
                self.error = "Riproduzione audio digitale: " + str(exc)

    def _video(self):
        pending = bytearray()
        size = self.width * self.height * 3
        try:
            while not self.stop.is_set() and self.connection is None:
                try:
                    self.connection, _ = self.listener.accept()
                    self.connection.settimeout(.2)
                except socket.timeout:
                    continue
            while not self.stop.is_set():
                try:
                    data = self.connection.recv(min(65536, size - len(pending)))
                except socket.timeout:
                    continue
                if not data:
                    break
                pending.extend(data)
                if len(pending) == size:
                    frame = np.frombuffer(pending, np.uint8).reshape(self.height, self.width, 3).copy()
                    pending.clear()
                    self.frames += 1
                    self.on_frame(frame)
        except (OSError, ValueError, RuntimeError) as exc:
            if not self.stop.is_set():
                self.error = "Riproduzione video digitale: " + str(exc)

    def _errors(self):
        try:
            while not self.stop.is_set():
                data = self.process.stderr.read(1024)
                if not data:
                    break
                self.tail = (self.tail + data)[-8192:]
        except (OSError, ValueError):
            pass

    def snapshot(self):
        if self.process is not None and self.process.poll() is not None and not self._closed:
            self.error = self.error or "FFmpeg ha terminato la riproduzione: " + self.tail.decode("utf-8", "replace")[-600:]
        return dict(video_frames=self.frames, played_frames=self.ring.played_frames,
                    ts_bytes=self.bytes_received, ts_dropped_bytes=self.dropped_bytes,
                    audio_underruns=self.ring.underruns, media_error=self.error)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1)
        for endpoint in (self.connection, self.listener):
            if endpoint is not None:
                endpoint.close()
        if self.stream is not None:
            try:
                self.stream.abort()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
        for thread in self.threads:
            thread.join(timeout=.3)
        if self.process is not None:
            for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                if pipe is not None:
                    pipe.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_args):
        self.close()
