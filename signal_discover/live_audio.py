"""One continuous receive-only HackRF session feeding one PortAudio stream.

Windows receives binary callbacks from libhackrf; other platforms use one
continuous hackrf_transfer process with its binary stdout pipe.

CLI source: https://github.com/greatscottgadgets/hackrf/blob/master/host/hackrf-tools/src/hackrf_transfer.c
Audio API: https://python-sounddevice.readthedocs.io/en/latest/api/streams.html
"""
from dataclasses import replace
from functools import lru_cache
import os
import queue
import subprocess
import threading
import time
from typing import Callable

import numpy as np

from . import backend
from .models import CaptureConfig
from .streaming_audio import AudioRingBuffer, StreamingDemodulator
from .live_rds import RDSWorker


IQ_BLOCK_SAMPLES = 200_000  # 25 ms at 8 MS/s; bounded independent of run time.
IQ_QUEUE_BLOCKS = 8
WATCHDOG_SECONDS = 3.


def _use_native():
    # Windows hackrf_transfer builds can expand LF bytes on stdout in text
    # mode. libhackrf delivers the original binary IQ without that ambiguity.
    return os.name == "nt"


def _native_receiver(config, callback):
    from .native_hackrf import NativeReceiver
    return NativeReceiver(config, callback)


def _stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=.25)


@lru_cache(maxsize=8)
def _demo_period(family, wide, offset):
    # The deterministic 1 kHz waveform and quarter-rate carrier repeat every
    # millisecond. Cache that period so Demo leaves CPU time for real-time DSP.
    samples = np.arange(8000, dtype=np.float64)
    tone = np.sin(2 * np.pi * 1000 * samples / 8_000_000)
    if family == "AM":
        baseband = .35 * (1 + .6 * tone)
    else:
        deviation = 55_000 if wide else 2500
        baseband = .45 * np.exp(-1j * deviation / 1000 * np.cos(2 * np.pi * 1000 * samples / 8_000_000))
    carrier = np.asarray([1, 1j, -1, -1j] if offset > 0 else [1, -1j, -1, 1j], np.complex64)
    iq = np.empty(8000, np.complex64)
    for index in range(4):
        iq[index::4] = baseband[index::4] * carrier[index]
    return iq


def _demo_iq(start, count, family, wide, offset):
    period = _demo_period(family, wide, offset)
    phase = start % len(period)
    return np.tile(period, (count + phase + len(period) - 1) // len(period))[phase:phase + count].copy()


def run_live(config: CaptureConfig, family: str, stop: threading.Event,
             on_update: Callable[[dict], None], volume: Callable[[], float]) -> dict:
    """Block until stopped; callbacks carry dictionaries, never touch Tk.

    Returns final counters on normal stop; failures raise after cleanup.
    Updates include ``error`` (empty on normal stop), ``cancelled``,
    ``state`` (starting/playing/stopped/error), and no IQ/audio payload. All
    receive and output resources are released before the final callback.
    """
    family = family.strip().upper()
    config.validate()
    # hackrf_transfer tunes integer Hz. Rounding before applying Fs/4 keeps
    # the inexpensive exact quadrature oscillator valid for weighted peaks.
    config = replace(config, frequency_hz=float(round(config.frequency_hz)), sample_rate=8_000_000)
    if family not in ("AM", "FM"):
        raise ValueError("L’ascolto in tempo reale supporta AM e FM.")
    started = time.monotonic()
    stats = dict(state="starting", demo=config.demo, frequency_hz=config.frequency_hz,
                 sample_rate=config.sample_rate, audio_rate=48_000, family=family,
                 transport="demo" if config.demo else "libhackrf" if _use_native() else "hackrf_transfer",
                 iq_samples=0, audio_frames=0, dropped_blocks=0, underruns=0,
                 audio_dropped_frames=0, device_underflows=0, buffered_ms=0.,
                 elapsed_s=0., cancelled=False, error="", stderr="")
    process = None
    native = None
    stream = None
    rds_worker = None
    threads = []
    finished = threading.Event()
    shutdown = threading.Event()
    packets = queue.Queue(maxsize=IQ_QUEUE_BLOCKS)
    reader_state = dict(sequence=0, dropped=0, error="", tail=b"", last_data=started)
    center = backend._capture_center(config)
    offset = config.frequency_hz - center
    demodulator = StreamingDemodulator(family, config.bandwidth_hint_hz, offset)
    ring = AudioRingBuffer(channels=demodulator.channels)
    stats["audio_channels"] = demodulator.channels
    pending = bytearray()

    def snapshot(state=None):
        if state:
            stats["state"] = state
        stats.update(elapsed_s=time.monotonic() - started,
                     dropped_blocks=reader_state["dropped"], underruns=ring.underruns,
                     audio_dropped_frames=ring.dropped_frames, device_underflows=ring.device_underflows,
                     buffered_ms=ring.available / 48., played_frames=ring.played_frames,
                     stderr=reader_state["tail"].decode("utf-8", errors="replace").strip())
        stats.update(demodulator.metadata)
        if rds_worker is not None:
            stats["rds"] = rds_worker.snapshot()
        stats["message"] = {"starting": "Avvio ascolto continuo…", "playing": "Ascolto continuo attivo",
                            "stopped": "Ascolto interrotto", "error": stats["error"]}[stats["state"]]
        if stats["state"] == "playing" and demodulator.wide:
            stats["message"] = "Ascolto FM stereo" if stats.get("stereo_locked") else "Ascolto FM mono · ricerca pilota stereo"
        return dict(stats)

    def feed(data):
        if shutdown.is_set():
            return
        reader_state["last_data"] = time.monotonic()
        pending.extend(data)
        while len(pending) >= IQ_BLOCK_SAMPLES * 2:
            packet = reader_state["sequence"], bytes(pending[:IQ_BLOCK_SAMPLES * 2])
            reader_state["sequence"] += 1
            del pending[:IQ_BLOCK_SAMPLES * 2]
            while not shutdown.is_set():
                try:
                    packets.put_nowait(packet)
                    break
                except queue.Full:
                    try:
                        packets.get_nowait()
                        reader_state["dropped"] += 1
                    except queue.Empty:
                        pass

    def receive():
        try:
            while not shutdown.is_set():
                data = process.stdout.read(IQ_BLOCK_SAMPLES * 2)
                if not data:
                    break
                feed(data)
        except (OSError, ValueError) as exc:
            if not shutdown.is_set():
                reader_state["error"] = str(exc)
        finally:
            finished.set()

    def drain_errors():
        try:
            while not shutdown.is_set():
                data = process.stderr.read(1024)
                if not data:
                    break
                reader_state["tail"] = (reader_state["tail"] + data)[-8192:]
        except (OSError, ValueError):
            pass

    try:
        if stop.is_set():
            stats["cancelled"] = True
            final = snapshot("stopped")
            on_update(final)
            return final
        try:
            import sounddevice
        except ImportError as exc:
            raise RuntimeError("Installa sounddevice per l’ascolto continuo.") from exc
        on_update(snapshot())
        stream = sounddevice.OutputStream(samplerate=48_000, channels=demodulator.channels, dtype="float32",
                                         blocksize=0, latency="low", callback=ring.callback)
        if demodulator.wide:
            rds_worker = RDSWorker(sample_rate=demodulator.mpx_rate)
        if not config.demo and _use_native():
            stats["transport"] = "libhackrf"
            native = _native_receiver(config, feed)
            native.start()
        elif not config.demo:
            stats["transport"] = "hackrf_transfer"
            command = [backend.find_tool("hackrf_transfer", config.tools_dir), "-r", "-",
                       "-f", str(int(center)), "-s", "8000000", "-l", str(config.lna_gain),
                       "-g", str(config.vga_gain), "-a", "0", "-p", "0"] + backend._serial_args(config.serial)
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       bufsize=0, **backend._process_options())
            for target in (receive, drain_errors):
                thread = threading.Thread(target=target, daemon=True)
                threads.append(thread)
                thread.start()
        audio_started = False
        expected_sequence = 0
        demo_count = 0
        deadline = time.monotonic()
        last_update = started
        while not stop.is_set():
            level = float(volume())
            ring.volume = min(1., max(0., level)) if np.isfinite(level) else 0.
            if config.demo:
                if stop.wait(max(0., deadline - time.monotonic())):
                    break
                iq = _demo_iq(demo_count, IQ_BLOCK_SAMPLES, family, demodulator.wide, offset)
                demo_count += IQ_BLOCK_SAMPLES
                deadline += IQ_BLOCK_SAMPLES / config.sample_rate
            else:
                try:
                    sequence, data = packets.get(timeout=.05)
                except queue.Empty:
                    if native is not None and not native.is_streaming:
                        raise RuntimeError("Ricezione HackRF terminata. " + native.error)
                    if finished.is_set():
                        detail = reader_state["error"] or reader_state["tail"].decode("utf-8", errors="replace").strip()
                        raise RuntimeError("Ricezione HackRF terminata. " + detail)
                    if time.monotonic() - reader_state["last_data"] > WATCHDOG_SECONDS:
                        raise RuntimeError("Nessun flusso IQ da HackRF: verifica USB e disponibilità del ricevitore.")
                    continue
                if sequence != expected_sequence:
                    demodulator = StreamingDemodulator(family, config.bandwidth_hint_hz, offset)
                    if rds_worker is not None:
                        rds_worker.feed(np.empty(0, np.float32), discontinuity=True)
                expected_sequence = sequence + 1
                raw = np.frombuffer(data, dtype=np.int8)
                iq = np.empty(len(raw) // 2, np.complex64)
                np.multiply(raw[0::2], 1 / 128., out=iq.real)
                np.multiply(raw[1::2], 1 / 128., out=iq.imag)
            audio = demodulator.process(iq)
            if stop.is_set():
                break
            ring.write(audio)
            if rds_worker is not None:
                rds_worker.feed(demodulator.last_mpx)
            stats["iq_samples"] += len(iq)
            stats["audio_frames"] += len(audio)
            if not audio_started and ring.available >= 4800:
                stream.start()
                audio_started = True
                on_update(snapshot("playing"))
            if audio_started and not stream.active:
                raise RuntimeError("Il dispositivo audio ha interrotto la riproduzione.")
            if time.monotonic() - last_update >= .5:
                on_update(snapshot())
                last_update = time.monotonic()
        stats["cancelled"] = stop.is_set()
    except Exception as exc:
        stats["error"] = str(exc)
    finally:
        shutdown.set()
        if native is not None:
            try:
                native.close()
                if native.error:
                    stats["error"] = stats["error"] or native.error
            except Exception as exc:
                stats["error"] = stats["error"] or "Chiusura HackRF non riuscita: " + str(exc)
        try:
            _stop_process(process)
        except (OSError, subprocess.TimeoutExpired) as exc:
            stats["error"] = stats["error"] or "Chiusura HackRF non riuscita: " + str(exc)
        if stream is not None:
            try:
                stream.abort()
            except Exception as exc:
                stats["error"] = stats["error"] or "Arresto audio non riuscito: " + str(exc)
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    stats["error"] = stats["error"] or "Chiusura audio non riuscita: " + str(exc)
        for thread in threads:
            thread.join(timeout=.1)
        if process is not None:
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()
        if rds_worker is not None:
            rds_worker.close()
    final = snapshot("error" if stats["error"] else "stopped")
    on_update(final)
    if stats["error"]:
        raise RuntimeError(stats["error"])
    return final
