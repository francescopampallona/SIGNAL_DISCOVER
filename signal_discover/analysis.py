"""Exploratory IQ measurements; labels are hypotheses, never protocol decoding.

The estimator deliberately does not infer encryption from entropy or from a
modulation family. None of those observations establishes payload encryption.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy import signal

from .models import Capture
from .broadcast_fm import measure_broadcast_fm


@dataclass
class AnalysisResult:
    frequency_hz: float
    occupied_bandwidth_hz: float
    snr_db: float
    modulation: str
    confidence: str
    alternatives: List[str]
    encryption_status: str
    encryption_reason: str
    metrics: Dict[str, float]
    notes: List[str]
    spectrum_frequencies_hz: np.ndarray
    spectrum_db: np.ndarray
    constellation: np.ndarray
    time_s: np.ndarray
    envelope: np.ndarray
    instantaneous_frequency_hz: np.ndarray


def _translate(samples: np.ndarray, offset: float, rate: float) -> np.ndarray:
    """Mix in modest chunks instead of allocating a capture-sized time array."""
    shifted = np.empty(samples.size, dtype=np.complex64)
    for start in range(0, samples.size, 262_144):
        end = min(samples.size, start + 262_144)
        phase = np.arange(start, end, dtype=np.float64) * (-2 * np.pi * offset / rate)
        shifted[start:end] = samples[start:end] * np.exp(1j * phase)
    return shifted


def _two_levels(values: np.ndarray, resolution: float) -> bool:
    """Require two well separated, populated frequency clusters with transitions."""
    if values.size < 256:
        return False
    work = values[::max(1, values.size // 50_000)]
    centers = np.percentile(work, [20, 80])
    for _ in range(10):
        left = abs(work - centers[0]) < abs(work - centers[1])
        if left.mean() < .12 or left.mean() > .88:
            return False
        centers = np.array([work[left].mean(), work[~left].mean()])
    spacing = abs(centers[1] - centers[0])
    error = np.sqrt(np.mean(np.minimum(abs(work - centers[0]), abs(work - centers[1])) ** 2))
    transitions = np.count_nonzero(np.diff(left))
    return bool(spacing > 4 * resolution and error < .13 * spacing and transitions >= 4)


def _select_window(samples: np.ndarray, rate: float, offset: float,
                   half_bandwidth: float, maximum: int) -> int:
    """Screen the whole recording, retaining only block-level target energy.

    The FFT is restricted to the requested channel, so an earlier loud emission
    elsewhere in the capture cannot win merely through its broadband RMS.
    Only eight FFT blocks are resident at once, independent of capture length.
    """
    if samples.size <= maximum:
        if not np.isfinite(samples).all():
            raise ValueError("I campioni IQ contengono valori non finiti.")
        return 0
    block_size = min(65_536, max(4096, 2 ** int(np.ceil(np.log2(rate / 1000)))))
    bins = np.fft.fftfreq(block_size, d=1 / rate)
    target = abs(bins - offset) <= max(half_bandwidth, rate / block_size)
    if not target.any():
        raise ValueError("La banda selezionata non è rappresentata dai campioni IQ.")
    window = np.hanning(block_size).astype(np.float32)
    normalization = block_size * float(np.sum(window ** 2))
    block_count = (samples.size + block_size - 1) // block_size
    energies = np.empty(block_count, dtype=np.float64)
    for block_start in range(0, block_count, 8):
        block_end = min(block_count, block_start + 8)
        start, end = block_start * block_size, min(samples.size, block_end * block_size)
        chunk = samples[start:end]
        if not np.isfinite(chunk).all():
            raise ValueError("I campioni IQ contengono valori non finiti.")
        padded = np.zeros((block_end - block_start, block_size), dtype=np.complex64)
        padded.reshape(-1)[:chunk.size] = chunk
        transformed = np.fft.fft(padded * window, axis=1)[:, target]
        energies[block_start:block_end] = np.sum(abs(transformed) ** 2, axis=1) / normalization
    edges = np.minimum(np.arange(block_count + 1) * block_size, samples.size)
    accumulated = np.concatenate(([0.], np.cumsum(energies * np.diff(edges))))
    starts = np.unique(np.append(np.arange(0, samples.size - maximum + 1, block_size),
                                 samples.size - maximum))
    # The cumulative integral accounts for a final partial block and windows
    # whose sample length is not an integer multiple of the screening block.
    window_energy = (np.interp(starts + maximum, edges, accumulated) -
                     np.interp(starts, edges, accumulated))
    return int(starts[np.argmax(window_energy)])


def analyze(capture: Capture, bandwidth_hint_hz: float = 100_000) -> AnalysisResult:
    """Measure a selected channel and suggest a conservative modulation family.

    ``bandwidth_hint_hz`` is the coarse sweep bandwidth, not a known channel
    allocation. Measurements are relative to the samples (dBFS/Hz), not dBm.
    The returned constellation has no symbol timing/carrier recovery.
    """
    source = np.asarray(capture.samples)
    rate = float(capture.sample_rate)
    if source.ndim != 1 or source.size < 4096 or not np.iscomplexobj(source):
        raise ValueError("Servono almeno 4096 campioni IQ complessi in un vettore.")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Frequenza di campionamento non valida.")
    if not np.isfinite(bandwidth_hint_hz) or bandwidth_hint_hz <= 0:
        raise ValueError("Larghezza di banda indicativa non valida.")
    if not np.isfinite(capture.center_hz) or not np.isfinite(capture.requested_hz):
        raise ValueError("Frequenze di acquisizione non valide.")
    offset = float(capture.requested_hz - capture.center_hz)
    room = rate / 2 - abs(offset)
    if room <= rate / 4096:
        raise ValueError("La frequenza selezionata è fuori dalla banda IQ utile.")
    notes = list(capture.notes)
    broadcast_band = 87_500_000 <= capture.requested_hz <= 108_000_000
    # A sweep can see just a momentary FM sideband or quiet carrier. Its width
    # must not truncate the RF channel used to search for multiplex evidence.
    hint = min(max(float(bandwidth_hint_hz), 200_000. if broadcast_band else 0.), .75 * rate)
    half_window = min(max(hint * 1.25, 12_500.), room * .85, rate * .45)
    maximum = max(4096, min(4_000_000, int(rate * .25)))
    selected_start = _select_window(source, rate, offset,
                                    min(half_window * .8, max(hint * .7, 5_000.)), maximum)
    source = source[selected_start:selected_start + maximum]
    if capture.samples.size > source.size:
        notes.append("Esaminata tutta l'acquisizione; misure sulla finestra con più energia nel canale, "
                     "da %.3f a %.3f s (durata %.3f s)." %
                     (selected_start / rate, (selected_start + source.size) / rate, source.size / rate))
    source = source.astype(np.complex64, copy=False)
    peak_adc = float(max(np.max(abs(source.real)), np.max(abs(source.imag))))
    clipping = float(np.mean((abs(source.real) >= .985) | (abs(source.imag) >= .985)))
    if clipping > .001:
        notes.append("Possibile saturazione ADC: ridurre il guadagno e ripetere la misura.")
    if bandwidth_hint_hz > .7 * rate or room < hint:
        notes.append("Il segnale può superare la banda acquisita: larghezza e modulazione non sono affidabili.")
    decimation = max(1, int(rate / max(half_window * 3, 100_000.)))
    mixed = _translate(source, offset, rate)
    channel = signal.resample_poly(mixed, 1, decimation).astype(np.complex64, copy=False)
    del mixed
    channel_rate = rate / decimation
    trim = min(64, channel.size // 10)
    channel = channel[trim:-trim] if trim else channel
    if channel.size < 512:
        raise ValueError("Acquisizione troppo breve per la larghezza di banda selezionata.")
    broadcast = measure_broadcast_fm(channel, channel_rate) if broadcast_band else None
    nperseg = min(4096, max(256, 2 ** int(np.floor(np.log2(channel.size // 4)))))
    freqs, psd = signal.welch(channel, fs=channel_rate, nperseg=nperseg,
                              noverlap=nperseg // 2, return_onesided=False,
                              detrend=False, scaling="density")
    freqs, psd = np.fft.fftshift(freqs), np.fft.fftshift(psd).astype(np.float64)
    resolution = channel_rate / nperseg
    visible = abs(freqs) <= half_window
    frequencies, density = freqs[visible], psd[visible]
    floor = max(float(np.percentile(density, 30)), 1e-20)
    search = abs(frequencies) <= min(half_window * .8, max(hint * .7, 5_000.))
    search_indices = np.flatnonzero(search)
    peak_index = int(search_indices[np.argmax(density[search])])
    peak_frequency = float(frequencies[peak_index])
    peak_contrast = float(10 * np.log10(max(density[peak_index], 1e-20) / floor))
    measure = abs(frequencies - peak_frequency) <= min(half_window, max(hint, 8 * resolution))
    measured_freqs, measured_power = frequencies[measure], density[measure]
    # Remove the estimated noise pedestal and weak residual noise bins before
    # integrating power; otherwise a narrow carrier inherits the capture width.
    excess = np.where(measured_power > floor * 2, np.maximum(measured_power - floor, 0), 0.)
    present = bool(peak_contrast >= 7 and excess.sum() > 0)
    low = high = peak_frequency
    if present:
        cumulative = np.cumsum(excess) / excess.sum()
        low = float(measured_freqs[min(np.searchsorted(cumulative, .005), measured_freqs.size - 1)])
        high = float(measured_freqs[min(np.searchsorted(cumulative, .995), measured_freqs.size - 1)])
        occupied = max(resolution, high - low + resolution)
        center_offset = float(np.sum(measured_freqs * excess) / excess.sum())
        occupied_mask = (measured_freqs >= low) & (measured_freqs <= high)
        snr = float(10 * np.log10(max(excess[occupied_mask].sum(), 1e-20) /
                                 (floor * max(1, occupied_mask.sum()))))
    else:
        occupied, snr, center_offset = 0., 0., 0.
    broadcast_verified = broadcast is not None and (broadcast.stereo_pilot or broadcast.mono_evidence)
    if broadcast_verified:
        center_offset = broadcast.metrics["fm_carrier_offset_hz"]
    # Refine the analysis channel around the measured emission. This rejects
    # adjacent channels outside the candidate bandwidth and improves envelope
    # measurements for narrow carriers acquired at multi-MHz sample rates.
    fine = _translate(channel, center_offset, channel_rate)
    cutoff = min(.42 * channel_rate, 100_000. if broadcast_verified else max(occupied * .75, 6 * resolution))
    taps = signal.firwin(129, cutoff, fs=channel_rate)
    fine = signal.lfilter(taps, [1.], fine)[128:].astype(np.complex64)
    if fine.size < 128:
        raise ValueError("Acquisizione troppo breve dopo il filtraggio del canale.")
    env = np.abs(fine)
    mean_env = max(float(np.mean(env)), 1e-12)
    env_cv = float(np.std(env) / mean_env)
    env_ratio = float(np.percentile(env, 10) / max(np.percentile(env, 90), 1e-12))
    inst = np.angle(fine[1:] * np.conj(fine[:-1])) * channel_rate / (2 * np.pi)
    reliable = (env[1:] > mean_env * .3) & (env[:-1] > mean_env * .3)
    valid_inst = inst[reliable]
    if valid_inst.size:
        freq_spread = float(np.percentile(valid_inst, 90) - np.percentile(valid_inst, 10))
        residual_offset = float(np.median(valid_inst))
    else:
        freq_spread, residual_offset = 0., 0.
    power = max(float(np.mean(env ** 2)), 1e-20)
    fourth = float(np.mean(env ** 4) / power ** 2)
    normalized = fine / np.sqrt(power)
    # Carrier correction is only a coarse aid for displaying the constellation;
    # without synchronization this is not a demodulator or a symbol decision.
    normalized = _translate(normalized, residual_offset, channel_rate)
    # Average short-window magnitudes so a small residual carrier offset does
    # not cancel an otherwise useful phase-order statistic over the capture.
    block_size = min(256, normalized.size)
    blocks = normalized[:normalized.size // block_size * block_size].reshape(-1, block_size)
    moment2 = float(np.mean(abs(np.mean(blocks ** 2, axis=1))))
    moment4 = float(np.mean(abs(np.mean(blocks ** 4, axis=1))))
    jump_fraction = float(np.mean(abs(inst) > channel_rate * .12))
    modulation = "Non determinata"
    confidence = "bassa"
    alternatives: List[str] = []
    if broadcast is not None and broadcast.stereo_pilot and clipping <= .02:
        modulation, confidence = "FM broadcast stereo (pilota 19 kHz rilevato)", "media"
        alternatives = ["Multiplex FM con pilota stereo; nome e messaggi RDS disponibili durante l’ascolto live, se ricevibili"]
        center_offset = broadcast.metrics["fm_carrier_offset_hz"]
        notes.append("Rilevato un pilota a 19 kHz nel discriminatore FM, presente in entrambe le metà "
                     "della cattura; verifica eseguita con canale RF di 200 kHz.")
    elif not present:
        notes.append("Nessun segnale sufficientemente distinto dal rumore nel canale selezionato.")
    elif snr < 6 or clipping > .02:
        notes.append("Qualità insufficiente per una stima utile della modulazione.")
    elif occupied <= 4 * resolution and env_cv < .22:
        modulation, confidence = "Portante / CW possibile", "media"
        alternatives = ["Tono di calibrazione", "Spuria del ricevitore"]
    elif env_ratio < .2 and env_cv > .4 and freq_spread < max(occupied * .15, 4 * resolution):
        modulation = "ASK / OOK possibile"
        alternatives = ["AM impulsiva", "Segnale intermittente"]
    elif env_cv > .12 and jump_fraction < .001 and freq_spread < max(occupied * .06, 3 * resolution):
        modulation, confidence = "AM possibile", "media"
        alternatives = ["ASK", "Somma di portanti vicine"]
    elif env_cv < .27 and _two_levels(valid_inst, resolution):
        modulation, confidence = "FSK a due livelli possibile", "media"
        alternatives = ["FM con modulante a due livelli", "CPFSK / GFSK"]
    elif env_cv < .32 and (moment2 > .45 or moment4 > .55) and jump_fraction > .001:
        modulation = "PSK possibile"
        alternatives = ["BPSK / QPSK", "AM a portante soppressa", "Modulazione di fase o frequenza"]
    elif env_cv < .25 and freq_spread > max(occupied * .06, 3 * resolution):
        modulation, confidence = "FM / modulazione angolare possibile", "media"
        alternatives = ["FSK multilivello", "PSK non sincronizzata"]
    elif env_cv > .3 and fourth > 1.4 and occupied > 12 * resolution:
        modulation = "Segnale complesso: QAM / OFDM possibili"
        alternatives = ["Più segnali sovrapposti", "Segnale digitale o rumore strutturato"]
    else:
        alternatives = ["Modulazione digitale non identificata", "Segnali sovrapposti"]
    if (broadcast is not None and broadcast.mono_evidence and clipping <= .02
            and modulation in ("Non determinata", "FM / modulazione angolare possibile")):
        modulation, confidence = "FM broadcast mono possibile", "bassa"
        alternatives = ["FM senza pilota stereo rilevabile", "Altra modulazione FM con contenuto a bassa frequenza"]
        notes.append("Discriminatore compatibile con audio FM, senza pilota stereo verificabile; "
                     "l'ipotesi mono resta incerta.")
    if present and (low <= frequencies[0] + resolution or high >= frequencies[-1] - resolution):
        notes.append("Spettro vicino al limite della finestra: ripetere con una banda maggiore.")
        confidence = "bassa"
    if room < hint or bandwidth_hint_hz > .7 * rate:
        confidence = "bassa"
    notes.extend([
        "Stima euristica della famiglia di modulazione, senza riconoscimento del protocollo o decodifica.",
        "Banda occupata al 99% dell'eccesso di potenza sopra il rumore stimato; segnali vicini possono alterarla.",
        "SNR stimato dal fondo spettrale; potenza relativa ai campioni, senza calibrazione in dBm.",
        "Costellazione non sincronizzata: i punti mostrati non sono simboli demodulati.",
    ])
    if capture.demo:
        notes.insert(0, "DEMO: campioni sintetici, nessuna ricezione radio reale.")
    count = min(fine.size - 1, max(256, int(channel_rate * .01)))
    stride = max(1, count // 2000)
    positions = np.arange(0, count, stride)
    constellation_stride = max(1, normalized.size // 3000)
    metrics = {
        "envelope_cv": env_cv, "envelope_p10_p90": env_ratio,
        "frequency_spread_hz": freq_spread, "spectral_peak_over_floor_db": peak_contrast,
        "power_fourth_moment": fourth, "second_moment": moment2, "fourth_moment": moment4,
        "phase_jump_fraction": jump_fraction, "clipped_fraction": clipping,
        "peak_component_fs": peak_adc, "fft_resolution_hz": float(resolution),
        "analysis_sample_rate": channel_rate, "analyzed_duration_s": source.size / rate,
        "selected_start_s": selected_start / rate, "capture_duration_s": capture.samples.size / rate,
    }
    if broadcast is not None:
        metrics.update(broadcast.metrics)
    return AnalysisResult(
        frequency_hz=float(capture.requested_hz + center_offset),
        occupied_bandwidth_hz=float(occupied), snr_db=snr,
        modulation=modulation, confidence=confidence, alternatives=alternatives,
        encryption_status="Indeterminabile",
        encryption_reason=("La sola forma d'onda IQ non dimostra se il contenuto è cifrato. "
                           "Servirebbero identificazione e decodifica del protocollo, con eventuali "
                           "indicatori di cifratura verificabili. Questa versione non li decodifica."),
        metrics=metrics, notes=notes,
        spectrum_frequencies_hz=capture.requested_hz + frequencies,
        spectrum_db=10 * np.log10(np.maximum(density, 1e-20)),
        constellation=normalized[::constellation_stride][:3000],
        time_s=positions / channel_rate, envelope=env[positions],
        instantaneous_frequency_hz=inst[positions],
    )
