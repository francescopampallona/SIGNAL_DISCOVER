"""Receive DAB with HackRF IQ and the official Windows welle-cli decoder.

The RTL-TCP connection carries locally received IQ, never an internet radio
stream. welle-cli validates the FIC and decodes audio; FFmpeg only converts its
local MP3 output to PCM. All subprocesses and queues belong to one session.
Protocol: https://github.com/AlbrechtL/welle.io/tree/v2.2/src/welle-cli

Upstream 2.2 binds its temporary HTTP port on all interfaces, not only localhost.
The IQ bridge and all clients use 127.0.0.1; the decoder exists only during RX.
No firewall exceptions, network sharing or remote clients are configured here.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from urllib.request import urlopen

import numpy as np
from scipy import signal

from .digital_channels import DAB_CHANNELS
from .models import CaptureConfig
from .streaming_audio import AudioRingBuffer, StreamingResampler


ROOT = Path(__file__).resolve().parent.parent
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IQ_RATE = 2_048_000
AUDIO_RATE = 48_000


def find_decoder():
    candidates = [ROOT / "tools/welle/runtime/welle-cli.exe"]
    if os.environ.get("SIGNAL_DISCOVER_WELLE_CLI"):
        candidates.insert(0, Path(os.environ["SIGNAL_DISCOVER_WELLE_CLI"]))
    found = shutil.which("welle-cli")
    if found:
        candidates.append(Path(found))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise RuntimeError("Decoder DAB mancante: eseguire tools/install_digital_decoders.py --dab.")


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    candidates = [Path(found)] if found else []
    candidates += [Path("C:/Program Files (x86)/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe"),
                   Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe")]
    for path in candidates:
        if path.is_file():
            return str(path)
    raise RuntimeError("FFmpeg non trovato: necessario per l'audio DAB.")


def _terminate(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=1.)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1.)


def _channel(frequency_hz):
    channel = min(DAB_CHANNELS, key=lambda item: abs(item.frequency_hz - frequency_hz))
    if abs(channel.frequency_hz - frequency_hz) > 1000:
        raise ValueError("La ricezione DAB richiede la frequenza centrale di un blocco VHF.")
    return channel.channel


def _label(value):
    if isinstance(value, dict):
        return str(value.get("fig2label") or value.get("label") or "").strip()
    return str(value or "").strip()


def parse_mux(payload, frequency_hz):
    """Only FIC-derived services are considered confirmed, never RF energy."""
    ensemble = payload.get("ensemble") or {}
    services = []
    for raw in payload.get("services") or []:
        components = [c for c in raw.get("components", []) if c.get("transportmode") == "audio"]
        if not components:
            continue
        sid = str(raw.get("sid", ""))
        try:
            sid_number = int(sid, 16)
        except (ValueError, TypeError):
            continue
        if sid_number <= 0:
            continue
        component = next((c for c in components if c.get("primary")), components[0])
        subchannel = component.get("subchannel") or {}
        services.append(dict(id=f"0x{sid_number:04x}", label=_label(raw.get("label")) or f"Servizio {sid}",
                             kind="audio", codec="DAB+ / HE-AAC" if component.get("ascty") in (63, "DAB+") else "DAB / MP2",
                             scrambled=bool(component.get("caflag")), bitrate_kbps=subchannel.get("bitrate", 0),
                             encrypted=bool(component.get("caflag")), audio_ready=raw.get("audiolevel") is not None,
                             dynamic_label=_label(raw.get("dls")), language=raw.get("languagestring", "")))
    demodulator = payload.get("demodulator") or {}
    confirmed = bool(services)
    system = "DAB+" if any(service["codec"].startswith("DAB+") for service in services) else "DAB" if services else "DAB/DAB+"
    return dict(system=system, frequency_hz=frequency_hz, channel=_channel(frequency_hz),
                source="hackrf", confirmed=confirmed, services=services,
                ensemble=_label(ensemble.get("label")), name=_label(ensemble.get("label")), ensemble_id=ensemble.get("id", ""),
                snr_db=demodulator.get("snr"), status="confirmed" if confirmed else "searching",
                message=f"{len(services)} servizi audio decodificati dal FIC." if confirmed else
                        "In attesa della sincronizzazione DAB e dei servizi FIC.")


class DabIQConverter:
    """Continuous 8 MS/s, Fs/4-offset CS8 -> 2.048 MS/s centred CU8."""
    def __init__(self, offset_hz):
        if abs(offset_hz) != 2_000_000:
            raise ValueError("Il ponte DAB richiede un offset di sintonia di 2 MHz.")
        direction = -1 if offset_hz > 0 else 1
        self.oscillator = np.array([1, direction * 1j, -1, -direction * 1j], np.complex64)
        self.phase = 0
        self.pending = b""
        taps = signal.firwin(129, 850_000, fs=8_000_000, window=("kaiser", 8.))
        self.decimate = StreamingResampler(taps, down=4, dtype=np.complex64)
        taps = signal.firwin(2561, 1 / 128, window=("kaiser", 8.)) * 128
        self.resample = StreamingResampler(taps, up=128, down=125, dtype=np.complex64)

    def process(self, data):
        data = self.pending + data
        self.pending = data[len(data) // 2 * 2:]
        values = np.frombuffer(data[:len(data) // 2 * 2], np.int8).reshape(-1, 2)
        x = (values[:, 0].astype(np.float32) + 1j * values[:, 1].astype(np.float32)) / 128
        for index in range(4):
            x[index::4] *= self.oscillator[(self.phase + index) % 4]
        self.phase = (self.phase + len(x)) % 4
        x = self.resample.process(self.decimate.process(x))
        out = np.empty((len(x), 2), np.uint8)
        # RTL-TCP's CU8 convention is (byte - 128) / 128. Round rather than
        # truncate, so a zero input remains exactly neutral and low-level
        # samples do not acquire the previous one-LSB negative DC bias.
        out[:, 0] = np.clip(np.rint(x.real * 128) + 128, 0, 255).astype(np.uint8)
        out[:, 1] = np.clip(np.rint(x.imag * 128) + 128, 0, 255).astype(np.uint8)
        return out.tobytes()


class _Session:
    def __init__(self, config, stop):
        config.validate()
        if config.demo:
            raise ValueError("Il decoder DAB richiede ricezione reale; i dati demo non sono stazioni ricevute.")
        self.config = replace(config, sample_rate=8_000_000, bandwidth_hint_hz=1_536_000.)
        self.channel = _channel(config.frequency_hz)
        self.stop = stop
        self.closed = threading.Event()
        self.connected = threading.Event()
        self.queue = queue.Queue(maxsize=12)
        self.logs = []
        self.error = ""
        self.cleanup_error = ""
        self.dropped = 0
        self.iq_bytes = 0
        self.process = None
        self.native = None
        self.client = None
        self.listener = None
        self.threads = []
        self.base_url = ""
        self.started = False

    def _log(self):
        for raw in iter(self.process.stderr.readline, b""):
            self.logs.append(raw.decode("utf-8", "replace").strip())
            del self.logs[:-30]

    def _put(self, block):
        try:
            self.queue.put_nowait(block)
        except queue.Full:
            self.dropped += 1

    def _bridge(self):
        try:
            while not self.closed.is_set():
                try:
                    self.client, _ = self.listener.accept()
                    break
                except socket.timeout:
                    if self.stop.is_set():
                        return
            if self.client is None:
                return
            self.client.settimeout(.3)
            self.client.sendall(b"RTL0" + struct.pack(">II", 5, 0))
            self.connected.set()
            converter = DabIQConverter(self.config.frequency_hz - self.native.center_hz)
            while not self.closed.is_set() and not self.stop.is_set():
                try:
                    block = self.queue.get(timeout=.2)
                except queue.Empty:
                    continue
                self.client.sendall(converter.process(block))
                self.iq_bytes += len(block)
                # RTL-TCP tuning commands refer to the already selected block.
                # Drain them without permitting a remote client to retune USB.
                import select
                if select.select([self.client], [], [], 0)[0]:
                    if not self.client.recv(4096):
                        raise RuntimeError("Connessione IQ con il decoder chiusa.")
        except Exception as exc:
            if not self.closed.is_set() and not self.stop.is_set():
                self.error = str(exc)

    def __enter__(self):
        from .native_hackrf import NativeReceiver
        decoder = find_decoder()
        try:
            self.listener = socket.socket()
            self.listener.bind(("127.0.0.1", 0))
            self.listener.listen(1)
            self.listener.settimeout(.2)
            iq_port = self.listener.getsockname()[1]
            with socket.socket() as available:
                available.bind(("127.0.0.1", 0))
                http_port = available.getsockname()[1]
            self.base_url = f"http://127.0.0.1:{http_port}"
            self.native = NativeReceiver(self.config, self._put)
            bridge = threading.Thread(target=self._bridge, daemon=True)
            bridge.start()
            self.threads.append(bridge)
            command = [str(decoder), "-c", self.channel, "-w", str(http_port), "-T", "-F",
                       f"rtl_tcp,127.0.0.1:{iq_port}"]
            self.process = subprocess.Popen(command, cwd=str(decoder.parent), stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                            creationflags=CREATE_NO_WINDOW)
            logger = threading.Thread(target=self._log, daemon=True)
            logger.start()
            self.threads.append(logger)
            deadline = time.monotonic() + 8
            while not self.connected.wait(.05):
                self.check()
                if self.stop.is_set():
                    return self
                if time.monotonic() > deadline:
                    raise RuntimeError("Il decoder DAB non si connette al ponte IQ locale.")
            if not self.stop.is_set():
                self.native.start()
                self.started = True
            return self
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.error:
            raise RuntimeError(self.error)
        if self.started and self.native:
            if getattr(self.native, "error", ""):
                raise RuntimeError(self.native.error)
            if not getattr(self.native, "is_streaming", True):
                raise RuntimeError("HackRF ha interrotto la ricezione DAB.")
        if self.process and self.process.poll() is not None:
            raise RuntimeError("Decoder DAB terminato: " + " | ".join(self.logs[-4:]))

    def mux(self):
        self.check()
        with urlopen(self.base_url + "/mux.json", timeout=.7) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise RuntimeError("Risposta del decoder DAB troppo grande.")
        return parse_mux(json.loads(raw), self.config.frequency_hz)

    def close(self):
        self.closed.set()
        if self.native is not None:
            try:
                self.native.close()
            except Exception as exc:
                self.error = self.error or str(exc)
                self.cleanup_error = str(exc)
            self.cleanup_error = self.cleanup_error or getattr(self.native, "error", "")
        for sock in (self.client, self.listener):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
        try:
            _terminate(self.process)
        except Exception as exc:
            self.cleanup_error = self.cleanup_error or str(exc)
        for thread in self.threads:
            thread.join(timeout=1.)
        if self.process and self.process.stderr:
            self.process.stderr.close()

    def __exit__(self, exception_type, *_args):
        self.close()
        if exception_type is None and self.cleanup_error:
            raise RuntimeError("Errore durante la chiusura della ricezione DAB: " + str(self.cleanup_error))


def probe(config: CaptureConfig, stop, on_update, timeout_s=12.):
    result = parse_mux({}, config.frequency_hz)
    started = time.monotonic()
    confirmed_at = None
    with _Session(config, stop) as session:
        while not stop.is_set() and time.monotonic() - started < timeout_s:
            session.check()
            try:
                result = session.mux()
            except (OSError, ValueError):
                stop.wait(.2)
                continue
            result.update(dropped_blocks=session.dropped, iq_samples=session.iq_bytes // 2,
                          detail=f"IQ {session.iq_bytes // 2:,} campioni · blocchi persi {session.dropped} · SNR {result.get('snr_db')} dB")
            on_update(dict(result))
            if result["confirmed"]:
                if confirmed_at is None:
                    confirmed_at = time.monotonic()
                # FIC service labels arrive over several consecutive frames.
                if time.monotonic() - confirmed_at >= 2:
                    break
            stop.wait(.35)
    result["status"] = "cancelled" if stop.is_set() else "confirmed" if result["confirmed"] else "no_lock"
    if not result["confirmed"] and not stop.is_set():
        result["message"] = "Nessun servizio DAB decodificato: verificare antenna VHF, posizione e guadagni."
    on_update(dict(result))
    return result


def receive(config: CaptureConfig, service, stop, on_update, on_audio=None, volume=lambda: 1.):
    """Continuous stereo playback, or ``on_audio(float32[N,2], 48000)``."""
    sid = str(service.get("id", ""))
    if not re.fullmatch(r"0x[0-9a-fA-F]{1,8}", sid):
        raise ValueError("Identificatore del servizio DAB non valido.")
    if service.get("scrambled"):
        raise RuntimeError("Il servizio segnala accesso condizionato; non è riproducibile.")
    ffmpeg = find_ffmpeg()
    pcm_process = None
    output = None
    reader = None
    audio_done = threading.Event()
    audio_error = []
    ring = AudioRingBuffer(capacity=24000, channels=2)
    stats = dict(system="DAB+" if str(service.get("codec", "")).startswith("DAB+") else "DAB",
                 frequency_hz=config.frequency_hz, channel=_channel(config.frequency_hz),
                 source="hackrf", state="starting", status="starting", service=dict(service),
                 message="Sincronizzazione DAB: " + str(service.get("label", sid)), detail="",
                 audio_rate=AUDIO_RATE, channels=2, audio_frames=0, cancelled=False, error="")
    on_update(dict(stats))
    try:
        with _Session(config, stop) as session:
            deadline = time.monotonic() + 25
            selected = None
            while not stop.is_set() and time.monotonic() < deadline:
                session.check()
                try:
                    mux = session.mux()
                    selected = next((s for s in mux["services"] if s["id"].lower() == sid.lower()), None)
                    if selected and selected.get("audio_ready"):
                        break
                except (OSError, ValueError):
                    pass
                stop.wait(.3)
            if stop.is_set():
                return dict(stats, state="stopped", status="stopped", cancelled=True)
            if selected is None:
                raise RuntimeError("Il servizio DAB selezionato non è più decodificabile.")
            if selected.get("scrambled"):
                raise RuntimeError("Il servizio ricevuto segnala accesso condizionato.")
            if on_audio is None:
                import sounddevice as sd
                output = sd.OutputStream(samplerate=AUDIO_RATE, channels=2, dtype="float32",
                                         callback=ring.callback, blocksize=960, latency="low")
                output.start()
            pcm_process = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-rw_timeout", "15000000", "-reconnect", "1", "-reconnect_on_http_error", "503",
                "-reconnect_delay_max", "2", "-i", session.base_url + "/mp3/" + str(int(sid, 16)),
                "-vn", "-f", "f32le", "-ac", "2", "-ar", str(AUDIO_RATE), "pipe:1"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW)

            def read_audio():
                pending = b""
                try:
                    while not stop.is_set() and not audio_done.is_set():
                        block = pcm_process.stdout.read(7680)
                        if not block:
                            break
                        pending += block
                        count = len(pending) // 8 * 8
                        if count:
                            samples = np.frombuffer(pending[:count], dtype="<f4").reshape(-1, 2).copy()
                            pending = pending[count:]
                            if on_audio is None:
                                ring.write(samples)
                            else:
                                on_audio(samples, AUDIO_RATE)
                            stats["audio_frames"] += len(samples)
                except Exception as exc:
                    audio_error.append(str(exc))
                finally:
                    audio_done.set()

            reader = threading.Thread(target=read_audio, daemon=True)
            reader.start()
            audio_started = time.monotonic()
            while not stop.is_set():
                session.check()
                if audio_done.is_set():
                    raise RuntimeError(audio_error[0] if audio_error else "Flusso audio DAB terminato.")
                if not stats["audio_frames"] and time.monotonic() - audio_started > 20:
                    raise RuntimeError("Servizio identificato, ma audio non decodificabile con il segnale attuale.")
                ring.volume = float(np.clip(volume(), 0., 1.))
                try:
                    mux = session.mux()
                    current = next((s for s in mux["services"] if s["id"].lower() == sid.lower()), selected)
                    stats.update(ensemble=mux["ensemble"], name=mux["ensemble"], service=current,
                                 dynamic_label=current.get("dynamic_label", ""),
                                 message=("Ascolto DAB: " if stats["audio_frames"] else "Decodifica audio: ") + current["label"],
                                 detail=" · ".join(str(value) for value in (current.get("codec"),
                                        current.get("dynamic_label"), f"SNR {mux['snr_db']} dB" if mux.get("snr_db") is not None else "") if value))
                except (OSError, ValueError):
                    pass
                stats.update(state="playing" if stats["audio_frames"] else "buffering", status="receiving",
                             dropped_blocks=session.dropped, underruns=ring.underruns,
                             audio_dropped_frames=ring.dropped_frames)
                on_update(dict(stats))
                stop.wait(.3)
    except Exception as exc:
        stats.update(state="error", status="error", error=str(exc))
        raise
    finally:
        audio_done.set()
        _terminate(pcm_process)
        if reader:
            reader.join(timeout=1.)
        if pcm_process and pcm_process.stdout:
            pcm_process.stdout.close()
        if output:
            try:
                output.stop()
            finally:
                output.close()
        stats.update(cancelled=stop.is_set())
        if not stats["error"]:
            stats.update(state="stopped", status="stopped")
        on_update(dict(stats))
    return stats
