"""HackRF command-line backend and deterministic receive-only demonstration.

No shell is involved and this module never requests transmission, antenna power,
or the RF amplifier. Power values from sweep are relative, uncalibrated dB.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

from .models import Candidate, Capture, CaptureConfig, ScanConfig, ScanResult, ScanUpdate


class CancelledError(RuntimeError):
    """An acquisition was cancelled by the user."""


def find_tool(name: str, tools_dir: str = "") -> str:
    if name not in ("hackrf_info", "hackrf_sweep", "hackrf_transfer"):
        raise ValueError("Strumento HackRF non riconosciuto.")
    if tools_dir.strip():
        base = Path(tools_dir).expanduser()
        for suffix in ((".exe", "") if os.name == "nt" else ("", ".exe")):
            candidate = base / (name + suffix)
            if candidate.is_file():
                return str(candidate.resolve())
        raise RuntimeError(f"{name} non trovato nella cartella {base}. Seleziona la cartella degli eseguibili HackRF.")
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(
        f"{name} non trovato. Installa HackRF Tools (su Windows: radioconda), "
        "poi seleziona la cartella degli eseguibili oppure aggiungila al PATH. "
        "La modalità Demo funziona senza hardware."
    )


def _process_options() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _serial_args(serial: str) -> List[str]:
    return ["-d", serial.strip()] if serial.strip() else []


def check_device(tools_dir: str = "", serial: str = "") -> str:
    # hackrf_info has no portable serial-selection switch. Show all devices.
    executable = find_tool("hackrf_info", tools_dir)
    try:
        result = subprocess.run(
            [executable], capture_output=True, text=True, errors="replace", timeout=12,
            **_process_options(),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("HackRF non risponde: verifica USB e chiudi gli altri programmi SDR.") from exc
    except OSError as exc:
        raise RuntimeError(f"Impossibile avviare hackrf_info: {exc}") from exc
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode or "no hackrf boards found" in output.lower():
        raise RuntimeError(output or "Nessun HackRF disponibile. Verifica driver e collegamento USB.")
    if serial.strip() and serial.strip().lower() not in output.lower():
        raise RuntimeError(f"Il seriale richiesto {serial.strip()} non compare tra i dispositivi disponibili.\n{output}")
    return output


def parse_sweep_line(line: str) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Parse one CSV row; non-CSV status lines are ignored.

    Frequencies are bin centres, not the row's lower edge. Rows may arrive out
    of frequency order and with independent timestamps in newer tool versions.
    """
    fields = next(csv.reader([line]))
    if len(fields) < 7:
        return None
    try:
        low, high, width = map(float, fields[2:5])
        powers = np.asarray([float(value) for value in fields[6:]], dtype=np.float64)
    except ValueError:
        return None
    if not all(np.isfinite([low, high, width])) or width <= 0 or high <= low:
        return None
    frequencies = low + (np.arange(len(powers)) + 0.5) * width
    valid = np.isfinite(powers) & (frequencies < high + width * 0.01)
    if not np.any(valid):
        return None
    return frequencies[valid], powers[valid], width


def _sorted_unique(frequencies: np.ndarray, powers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(frequencies) == 0:
        return frequencies, powers
    order = np.argsort(frequencies)
    frequencies, powers = frequencies[order], powers[order]
    unique, indices = np.unique(frequencies, return_index=True)
    return unique, np.maximum.reduceat(powers, indices)


def detect_signals(
    frequencies: np.ndarray, powers: np.ndarray, bin_width: float, threshold_db: float,
) -> List[Candidate]:
    """Group adjacent threshold crossings against a regional noise estimate.

    A 20th-percentile background over at least 50 MHz helps retain wide signals.
    This is an energy detector, not a guarantee of occupancy or station identity.
    """
    frequencies, powers = _sorted_unique(np.asarray(frequencies), np.asarray(powers))
    if len(frequencies) < 2:
        return []
    block_size = max(64, int(50_000_000 / bin_width))
    centres, floors = [], []
    for start in range(0, len(powers), block_size):
        stop = min(start + block_size, len(powers))
        centres.append(float(np.mean(frequencies[start:stop])))
        floors.append(float(np.percentile(powers[start:stop], 20)))
    floors = median_filter(np.asarray(floors), size=min(3, len(floors) // 2 * 2 + 1), mode="nearest")
    noise = np.interp(frequencies, centres, floors)
    excess = powers - noise
    active = excess >= threshold_db
    indices = np.flatnonzero(active)
    if len(indices) == 0:
        return []
    # Join short, shallow threshold dips inside one occupied band. Deep nulls
    # and missing frequencies remain separate, as do well-separated carriers.
    for left, right in zip(indices[:-1], indices[1:]):
        if (1 < right - left <= 3
                and np.all(np.diff(frequencies[left:right + 1]) <= bin_width * 1.6)
                and np.all(excess[left + 1:right] >= threshold_db - 3)):
            active[left + 1:right] = True
    indices = np.flatnonzero(active)
    splits = np.flatnonzero((np.diff(indices) > 1) | (np.diff(frequencies[indices]) > bin_width * 1.6)) + 1
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    candidates = []
    for group in np.split(indices, splits):
        peak = group[np.argmax(powers[group])]
        weights = np.power(10.0, (powers[group] - powers[peak]) / 10.0)
        centre = float(np.sum(frequencies[group] * weights) / np.sum(weights))
        candidates.append(Candidate(
            frequency_hz=centre,
            bandwidth_hz=float(frequencies[group[-1]] - frequencies[group[0]] + bin_width),
            power_db=float(powers[peak]), noise_db=float(noise[peak]),
            snr_db=float(powers[peak] - noise[peak]), first_seen=now, last_seen=now,
        ))
    return candidates


def _merge_tracks(tracks: List[Candidate], detected: List[Candidate], bin_width: float) -> None:
    """Match at most once per pass, preserving maximum observed power/width."""
    used = set()
    for candidate in detected:
        matches = [
            (abs(track.frequency_hz - candidate.frequency_hz), index)
            for index, track in enumerate(tracks)
            if index not in used and abs(track.frequency_hz - candidate.frequency_hz)
            <= max(bin_width * 1.5, min(track.bandwidth_hz, candidate.bandwidth_hz) * 0.5)
        ]
        if not matches:
            tracks.append(candidate)
            used.add(len(tracks) - 1)
            continue
        _, index = min(matches)
        used.add(index)
        track = tracks[index]
        track.frequency_hz = (track.frequency_hz * track.hits + candidate.frequency_hz) / (track.hits + 1)
        track.hits += 1
        track.bandwidth_hz = max(track.bandwidth_hz, candidate.bandwidth_hz)
        track.last_seen = candidate.last_seen
        if candidate.power_db > track.power_db:
            track.power_db = candidate.power_db
            track.noise_db = candidate.noise_db
            track.snr_db = candidate.snr_db


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def _stderr_text(stream) -> str:
    stream.seek(0, os.SEEK_END)
    stream.seek(max(0, stream.tell() - 8000))
    return stream.read().decode("utf-8", errors="replace").strip()


def _hardware_pass(config: ScanConfig, stop: threading.Event, progress: Callable[[float], None]):
    executable = find_tool("hackrf_sweep", config.tools_dir)
    # hackrf_sweep's parse_u32_range accepts integer MHz only. Enclose the
    # requested interval, then retain only its exact bin centres below.
    sweep_range = f"{math.floor(config.start_mhz)}:{math.ceil(config.end_mhz)}"
    command = [
        executable, "-f", sweep_range, "-w", str(config.bin_width_hz),
        "-l", str(config.lna_gain), "-g", str(config.vga_gain), "-a", "0", "-p", "0", "-1",
    ] + _serial_args(config.serial)
    messages = queue.Queue()
    frequencies, powers = [], []
    actual_width = float(config.bin_width_hz)
    coverage = 0.0
    last_update = 0.0
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=errors, text=True,
                encoding="utf-8", errors="replace", bufsize=1, **_process_options(),
            )
        except OSError as exc:
            raise RuntimeError(f"Impossibile avviare hackrf_sweep: {exc}") from exc

        def read_stdout():
            try:
                for line in process.stdout:
                    messages.put(line)
            finally:
                messages.put(None)

        reader = threading.Thread(target=read_stdout, daemon=True)
        reader.start()
        started = time.monotonic()
        try:
            while True:
                if stop.is_set():
                    raise CancelledError("Scansione interrotta.")
                if time.monotonic() - started > 180:
                    raise RuntimeError("Timeout scansione (180 s): controlla USB, driver e disponibilità del dispositivo.")
                try:
                    line = messages.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                row = parse_sweep_line(line)
                if row is None:
                    continue
                row_f, row_p, actual_width = row
                keep = (row_f >= config.start_mhz * 1e6) & (row_f < config.end_mhz * 1e6)
                row_f, row_p = row_f[keep], row_p[keep]
                frequencies.append(row_f)
                powers.append(row_p)
                coverage += len(row_f) * actual_width
                if time.monotonic() - last_update > 0.15:
                    progress(min(0.99, coverage / ((config.end_mhz - config.start_mhz) * 1e6)))
                    last_update = time.monotonic()
            try:
                returncode = process.wait(timeout=5)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("hackrf_sweep non ha terminato correttamente.") from exc
            if returncode:
                raise RuntimeError(_stderr_text(errors) or f"hackrf_sweep terminato con codice {returncode}.")
        finally:
            _stop_process(process)
            reader.join(timeout=2)
            if process.stdout:
                process.stdout.close()
        if not frequencies or not any(len(part) for part in frequencies):
            raise RuntimeError("HackRF non ha restituito dati di spettro validi.\n" + _stderr_text(errors))
    result_f, result_p = _sorted_unique(np.concatenate(frequencies), np.concatenate(powers))
    start_hz, end_hz = config.start_mhz * 1e6, config.end_mhz * 1e6
    missing_edges = (result_f[0] - start_hz > actual_width * 1.1
                     or end_hz - result_f[-1] > actual_width * 1.1)
    missing_rows = np.any(np.diff(result_f) > actual_width * 1.6)
    if missing_edges or missing_rows:
        covered = min(1.0, len(result_f) * actual_width / (end_hz - start_hz))
        raise RuntimeError(
            f"Scansione incompleta: dati validi su circa {covered:.1%} dell'intervallo, "
            "con intervalli mancanti. Verifica USB/driver e ripeti; la passata non viene conteggiata."
        )
    return result_f, result_p, actual_width


# Centre, occupied width, height above noise, demonstration waveform.
DEMO_SIGNALS = (
    (1_200_000.0, 8_000.0, 27.0, "AM"),
    (6_050_000.0, 8_000.0, 27.0, "AM"),
    (7_100_000.0, 8_000.0, 27.0, "AM"),
    (9_650_000.0, 8_000.0, 27.0, "AM"),
    (27_125_000.0, 10_000.0, 30.0, "AM"),
    (100_100_000.0, 180_000.0, 36.0, "FM"),
    (104_600_000.0, 160_000.0, 30.0, "FM"),
    (145_500_000.0, 18_000.0, 27.0, "PSK"),
    (433_920_000.0, 45_000.0, 31.0, "FSK"),
    (868_300_000.0, 125_000.0, 29.0, "FSK"),
    (1_090_000_000.0, 2_000_000.0, 23.0, "OOK"),
    (2_437_000_000.0, 16_000_000.0, 25.0, "NOISE"),
    (5_800_000_000.0, 8_000_000.0, 24.0, "NOISE"),
)


def _demo_pass(config: ScanConfig, stop: threading.Event, pass_index: int, progress):
    rng = np.random.default_rng(4100 + pass_index)
    width = float(config.bin_width_hz)
    f = np.arange(config.start_mhz * 1e6 + width / 2, config.end_mhz * 1e6, width)
    p = -87 + 2 * np.sin(f / 5e8) + rng.normal(0, 1.1, len(f))
    for centre, bandwidth, height, _ in DEMO_SIGNALS:
        if not config.start_mhz * 1e6 <= centre < config.end_mhz * 1e6 or len(f) == 0:
            continue
        effective_width = max(bandwidth, width * 0.8)
        envelope = np.exp(-0.5 * ((f - centre) / (effective_width / 2.5)) ** 4)
        p += height * envelope
        nearest = int(np.argmin(abs(f - centre)))
        p[nearest] = max(p[nearest], -87 + height + rng.normal(0, 0.3))
    for step in range(12):
        if stop.wait(0.035):
            raise CancelledError("Scansione dimostrativa interrotta.")
        progress((step + 1) / 12)
    return f, p, width


def scan(config: ScanConfig, stop: threading.Event, on_update: Callable[[ScanUpdate], None]) -> ScanResult:
    config.validate()
    if not config.demo and not stop.is_set():
        find_tool("hackrf_sweep", config.tools_dir)
    frequencies, powers = np.empty(0), np.empty(0)
    tracks: List[Candidate] = []
    completed = 0

    def result() -> ScanResult:
        # Copy tracks so queued GUI snapshots cannot be mutated by later passes.
        signals = [Candidate(**vars(item)) for item in tracks if item.hits >= config.min_hits]
        signals.sort(key=lambda item: item.frequency_hz)
        return ScanResult(frequencies, powers, signals, completed, config.sweeps, config.demo)

    for index in range(config.sweeps):
        if stop.is_set():
            break

        def progress(fraction):
            on_update(ScanUpdate(
                (index + fraction) / config.sweeps,
                f"{'DEMO · ' if config.demo else ''}Passata {index + 1}/{config.sweeps} · {fraction:.0%}",
            ))

        try:
            if config.demo:
                new_f, new_p, width = _demo_pass(config, stop, index, progress)
            else:
                new_f, new_p, width = _hardware_pass(config, stop, progress)
        except CancelledError:
            break
        if len(frequencies) == len(new_f) and np.array_equal(frequencies, new_f):
            powers = np.maximum(powers, new_p)
        else:
            frequencies, powers = _sorted_unique(
                np.concatenate((frequencies, new_f)), np.concatenate((powers, new_p)),
            )
        _merge_tracks(tracks, detect_signals(new_f, new_p, width, config.threshold_db), width)
        completed += 1
        snapshot = result()
        on_update(ScanUpdate(
            completed / config.sweeps,
            f"Passata {completed}/{config.sweeps} completata · {len(snapshot.signals)} segnali", snapshot,
        ))
    return result()


def _capture_center(config: CaptureConfig) -> float:
    # Offset target by Fs/4 to separate it from the hardware's DC spur.
    offset = config.sample_rate / 4
    centre = config.frequency_hz + offset
    if centre > 6e9:
        centre = config.frequency_hz - offset
    return float(min(6e9, max(1e6, round(centre))))


def _demo_capture(config: CaptureConfig, stop: threading.Event) -> Capture:
    if stop.wait(0.12):
        raise CancelledError("Acquisizione interrotta.")
    requested_count = int(config.sample_rate * config.duration_s)
    # The analysis uses at most .25 s / four million samples. Generate only
    # that useful window in Demo instead of allocating gigabytes for a long
    # simulated capture. Real hardware acquisitions retain the requested size.
    count = min(requested_count, int(config.sample_rate * 0.25), 4_000_000)
    rng = np.random.default_rng(7301)
    closest = min(DEMO_SIGNALS, key=lambda row: abs(row[0] - config.frequency_hz))
    nominal, bandwidth, _, kind = closest
    if abs(nominal - config.frequency_hz) > max(config.bandwidth_hint_hz, bandwidth, 250_000):
        nominal, bandwidth, kind = config.frequency_hz, config.bandwidth_hint_hz, "NOISE"
    centre = _capture_center(config)
    t = np.arange(count, dtype=np.float64) / config.sample_rate
    if kind == "AM":
        baseband = 0.38 * (1 + 0.65 * np.sin(2 * np.pi * 1500 * t))
    elif kind == "FM":
        baseband = 0.48 * np.exp(1j * (55 * np.sin(2 * np.pi * 1000 * t) + 4 * np.sin(2 * np.pi * 3100 * t)))
    elif kind == "FSK":
        symbol_rate = max(2000, bandwidth / 4)
        symbol_index = (t * symbol_rate).astype(int)
        bits = rng.choice([-1.0, 1.0], int(symbol_index[-1]) + 1)
        phase = np.cumsum(bits[symbol_index] * (bandwidth / 5) * 2 * np.pi / config.sample_rate)
        baseband = 0.5 * np.exp(1j * phase)
    elif kind == "PSK":
        symbol_index = (t * 6000).astype(int)
        symbols = rng.choice([-1.0, 1.0], int(symbol_index[-1]) + 1)
        baseband = 0.5 * symbols[symbol_index]
    elif kind == "OOK":
        symbol_index = (t * 500_000).astype(int)
        symbols = rng.integers(0, 2, int(symbol_index[-1]) + 1)
        baseband = 0.6 * symbols[symbol_index]
    else:
        baseband = (rng.normal(0, 0.22, count) + 1j * rng.normal(0, 0.22, count))
        cutoff = min(0.8, bandwidth / config.sample_rate)
        baseband = signal.sosfilt(signal.butter(5, cutoff, output="sos"), baseband)
    shifted = baseband * np.exp(2j * np.pi * (nominal - centre) * t)
    noise = rng.normal(0, 0.012, count) + 1j * rng.normal(0, 0.012, count)
    samples = (shifted + noise + (0.015 + 0.008j)).astype(np.complex64)
    if stop.is_set():
        raise CancelledError("Acquisizione interrotta.")
    notes = [f"DEMO: campioni sintetici ({kind}), nessuna ricezione radio reale."]
    if count < requested_count:
        notes.append(f"DEMO: generati {count / config.sample_rate:.3f} s, pari alla finestra massima utile all'analisi, per limitare la memoria.")
    return Capture(samples, config.sample_rate, centre, config.frequency_hz, True, notes)


def capture(config: CaptureConfig, stop: threading.Event) -> Capture:
    config.validate()
    if stop.is_set():
        raise CancelledError("Acquisizione interrotta.")
    if config.demo:
        return _demo_capture(config, stop)
    executable = find_tool("hackrf_transfer", config.tools_dir)
    count = int(config.sample_rate * config.duration_s)
    centre = _capture_center(config)
    with tempfile.TemporaryDirectory(prefix="signal_discover_") as temporary:
        destination = Path(temporary) / "capture.cs8"
        command = [
            executable, "-r", str(destination), "-f", str(int(centre)), "-s", str(config.sample_rate),
            "-n", str(count), "-l", str(config.lna_gain), "-g", str(config.vga_gain),
            "-a", "0", "-p", "0",
        ] + _serial_args(config.serial)
        with tempfile.TemporaryFile() as errors:
            try:
                process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors, **_process_options())
            except OSError as exc:
                raise RuntimeError(f"Impossibile avviare hackrf_transfer: {exc}") from exc
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if stop.wait(0.05):
                        raise CancelledError("Acquisizione interrotta.")
                    if time.monotonic() - started > max(15, config.duration_s + 10):
                        raise RuntimeError("Timeout acquisizione: verifica il collegamento USB e chiudi altri programmi SDR.")
                if stop.is_set():
                    raise CancelledError("Acquisizione interrotta.")
                if process.returncode:
                    raise RuntimeError(_stderr_text(errors) or f"hackrf_transfer terminato con codice {process.returncode}.")
            finally:
                _stop_process(process)
            if not destination.exists():
                raise RuntimeError("HackRF non ha prodotto il file IQ.\n" + _stderr_text(errors))
            raw = np.fromfile(destination, dtype=np.int8, count=count * 2)
            if len(raw) < count * 2:
                raise RuntimeError(f"Acquisizione incompleta: ricevuti {len(raw) // 2} campioni su {count}. Riprova con una durata inferiore.")
    samples = np.empty(count, dtype=np.complex64)
    np.divide(raw[0::2], 128.0, out=samples.real)
    np.divide(raw[1::2], 128.0, out=samples.imag)
    notes = ["Ricezione IQ signed 8-bit; sintonia spostata per separare il segnale dal picco DC."]
    clipped = 0
    for start in range(0, len(raw), 1_000_000):
        chunk = raw[start:start + 1_000_000]
        clipped += np.count_nonzero((chunk <= -126) | (chunk >= 126))
    clipping = clipped / len(raw)
    if clipping > 0.001:
        notes.append(f"Possibile saturazione ADC ({clipping:.1%} dei valori): riduci LNA/VGA e ripeti.")
    return Capture(samples, config.sample_rate, centre, config.frequency_hz, False, notes)
