"""Experimental monochrome analog television preview from received IQ.

This is a synchronization-gated luminance decoder, not a generic video detector.
It does not decode colour, DVB/ATSC, compressed streams or encrypted payloads.
Timing references: ITU-R BT.470, https://www.itu.int/rec/R-REC-BT.470/en
and https://www.analog.com/en/resources/technical-articles/basics-of-analog-video.html
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional

import numpy as np
from scipy import signal

from .models import Capture


@dataclass
class VideoPreview:
    frames: List[np.ndarray]
    frame_rate: float
    standard: str
    confidence: str
    notes: List[str]
    evidence: Dict[str, float]


def _composite(capture: Capture, family: str, bandwidth: float):
    """Translate and isolate the target before envelope/FM demodulation."""
    source = np.asarray(capture.samples)
    rate = float(capture.sample_rate)
    if source.ndim != 1 or source.size < 4096 or not np.iscomplexobj(source):
        raise ValueError("Servono campioni IQ complessi per la ricerca video.")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Campionamento video non valido.")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Banda video indicativa non valida.")
    if not np.isfinite(capture.center_hz) or not np.isfinite(capture.requested_hz):
        raise ValueError("Frequenze video non valide.")
    offset = float(capture.requested_hz - capture.center_hz)
    room = rate / 2 - abs(offset)
    if room <= 0:
        raise ValueError("Frequenza selezionata fuori dalla banda IQ.")
    if rate < 1_000_000 or bandwidth < 500_000 or room < 500_000:
        return None
    # A quarter second is ample for repeated field synchronisms. Bound both
    # native processing memory and playback size independently of capture length.
    source = source[:min(source.size, int(rate * .32))]
    if source.size / rate < .065:
        return None
    if not np.isfinite(source).all():
        raise ValueError("Campioni video non finiti.")
    if float(np.mean(abs(source) ** 2)) < 1e-12:
        return None
    if np.mean((abs(source.real) >= .985) | (abs(source.imag) >= .985)) > .10:
        return None
    mixed = np.empty(source.size, dtype=np.complex64)
    for start in range(0, source.size, 131_072):
        end = min(source.size, start + 131_072)
        phase = np.arange(start, end, dtype=np.float64) * (-2j * np.pi * offset / rate)
        mixed[start:end] = source[start:end] * np.exp(phase)
    cutoff = min(room * .9, rate * .45, max(600_000., bandwidth * .65))
    sos = signal.butter(5, cutoff, fs=rate, output="sos").astype(np.float32)
    channel = signal.sosfilt(sos, mixed)
    del mixed
    if family == "AM":
        baseband = abs(channel).astype(np.float32)
    else:
        baseband = np.angle(channel[1:] * np.conj(channel[:-1])).astype(np.float32)
    del channel
    output_rate = min(2_000_000, int(round(rate)))
    ratio = Fraction(output_rate, int(round(rate)))
    composite = signal.resample_poly(baseband, ratio.numerator, ratio.denominator).astype(np.float32)
    # Trim filter startup rather than letting an RF turn-on transient imitate a
    # broad vertical-sync pulse. Coordinate origins remain relative to this data.
    composite = composite[min(128, composite.size // 100):]
    return composite, float(output_rate), source.size / rate, cutoff


def _runs(mask: np.ndarray):
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    # Runs cut by either acquisition boundary are not measured pulses.
    valid = (starts > 0) & (ends < mask.size)
    return starts[valid], ends[valid]


def _synchronisms(composite: np.ndarray, rate: float, polarity: int):
    values = composite * polarity
    sync_level, blank_guess, high_level = np.percentile(values, [1, 12, 99])
    span = high_level - sync_level
    if span < 1e-9 or blank_guess - sync_level < .025 * span:
        return None
    threshold = sync_level + .5 * (blank_guess - sync_level)
    starts, ends = _runs(values < threshold)
    widths_us = (ends - starts) * 1e6 / rate
    horizontal = starts[(widths_us >= 3.5) & (widths_us <= 6.5)]
    if horizontal.size < 500:
        return None
    gaps = np.diff(horizontal) / rate
    normal_gaps = gaps[(gaps >= 60e-6) & (gaps <= 67e-6)]
    if normal_gaps.size < .75 * gaps.size:
        return None
    measured_line = float(np.mean(normal_gaps))
    jitter = float(np.sqrt(np.mean((normal_gaps - measured_line) ** 2)))
    if jitter > .8e-6:
        return None
    equalizing = starts[(widths_us >= 1.5) & (widths_us <= 3.25)]
    broad = starts[(widths_us >= 20) & (widths_us <= 30.5)]
    if broad.size < 12:
        return None
    groups = np.split(broad, np.flatnonzero(np.diff(broad) / rate > 45e-6) + 1)
    anchors = []
    for group in groups:
        if not 4 <= group.size <= 8:
            continue
        intervals = np.diff(group) / rate
        if np.max(abs(intervals - measured_line / 2)) > 1.5e-6:
            continue
        before = equalizing[(equalizing > group[0] - rate * 220e-6) & (equalizing < group[0])]
        after = equalizing[(equalizing > group[-1]) & (equalizing < group[-1] + rate * 240e-6)]
        if before.size < 3 or after.size < 3:
            continue
        anchors.append(int(group[0]))
    if len(anchors) < 3:
        return None
    anchors = np.asarray(anchors)
    # Timing alone cannot distinguish PAL from SECAM, or NTSC from other
    # systems sharing its line/field cadence. Report cadence plus compatibility.
    standards = (
        (64e-6, .020, 5, 24, 288, "625/50 (compatibile PAL/SECAM, B/N)"),
        (1 / 15734.265734, 1001 / 60000, 6, 21, 240, "525/59.94 (compatibile NTSC, B/N)"),
    )
    best = None
    for line, field, preeq, active_start, height, name in standards:
        if abs(measured_line - line) > .45e-6:
            continue
        field_gaps = np.diff(anchors) / rate
        valid = abs(field_gaps - field) < field * .008
        if np.count_nonzero(valid) < 2 or np.mean(valid) < .80:
            continue
        field_period = float(np.mean(field_gaps[valid]))
        # Field period is the stronger standard discriminator when a 2 MHz
        # preview quantizes some horizontal edges to half-microsecond steps.
        score = abs(field_period - field) / field + abs(measured_line - line) / line
        candidate = (score, values, horizontal, anchors, line, field_period, preeq,
                     active_start, height, name, sync_level, blank_guess, jitter)
        if best is None or candidate[0] < best[0]:
            best = candidate
    return best


def _render(sync, rate):
    (_, values, horizontal, anchors, line, field_period, preeq,
     active_start, height, name, sync_level, blank_guess, jitter) = sync
    line_samples = line * rate
    frames = []
    for anchor in anchors[:-1]:
        field_start = anchor - preeq * line_samples / 2
        first_active = field_start + active_start * line_samples
        field_end = field_start + field_period * rate - line_samples * .5
        rows = horizontal[(horizontal >= first_active - 1) & (horizontal < field_end)]
        if rows.size < height * .93:
            continue
        rows = rows[:height]
        # Missing lines should not silently stretch a broken synchronization.
        if np.mean(abs(np.diff(rows) - line_samples) > rate * 1e-6) > .03:
            continue
        left_us = 10.5 if height == 288 else 10.4
        right_us = 62.0 if height == 288 else 61.7
        positions = rows[:, None] + np.linspace(left_us, right_us, 320)[None, :] * rate * 1e-6
        if positions[-1, -1] >= values.size:
            continue
        # Linear sampling avoids a row-sized FFT or an image dependency.
        low = positions.astype(np.int64)
        fraction = positions - low
        samples = values[low] * (1 - fraction) + values[low + 1] * fraction
        porch_indices = rows[:, None] + np.arange(int(rate * 6e-6), int(rate * 8.5e-6))[None, :]
        black = float(np.median(values[porch_indices.astype(np.int64)]))
        sync_depth = max(black - sync_level, (blank_guess - sync_level) * .5, 1e-9)
        # Luminance range relative to the measured sync depth; never make
        # unstructured noise look like a picture by aggressive per-row contrast.
        image = np.clip((samples - black) / (sync_depth * (7 / 3)) * 255, 0, 255).astype(np.uint8)
        if image.shape[0] != height:
            image = image[np.linspace(0, image.shape[0] - 1, height).round().astype(int)]
        frames.append(image)
        if len(frames) >= 12:
            break
    if len(frames) < 2:
        return None
    return VideoPreview(
        frames=frames, frame_rate=float(1 / field_period), standard=name, confidence="media",
        notes=[
            "Anteprima sperimentale in bianco e nero: sincronismi orizzontali e verticali verificati.",
            "Ogni immagine è un singolo campo video; non viene ricostruita l'interlacciatura completa.",
            "La temporizzazione non identifica il sistema colore: PAL/SECAM/NTSC non sono decodificati a colori.",
            "La banda limitata riduce la risoluzione orizzontale. Nessun supporto per DVB, ATSC o video cifrato.",
        ],
        evidence={"horizontal_pulses": float(horizontal.size), "vertical_groups": float(anchors.size),
                  "horizontal_period_us": float(line * 1e6), "field_period_ms": float(field_period * 1e3),
                  "horizontal_jitter_us": float(jitter * 1e6), "sync_depth": float(blank_guess - sync_level)},
    )


def decode_analog_video(capture: Capture, family: str,
                        bandwidth_hint_hz: float) -> Optional[VideoPreview]:
    """Decode a bounded field sequence only after repeated TV sync is present.

    ``None`` means no supported synchronized analog video was established, not
    that the signal cannot carry video in some other format.
    """
    if family not in ("AM", "FM"):
        return None
    result = _composite(capture, family, float(bandwidth_hint_hz))
    if result is None:
        return None
    composite, rate, processed_duration, cutoff = result
    candidates = []
    for polarity in (1, -1):
        sync = _synchronisms(composite, rate, polarity)
        if sync is not None:
            candidates.append((sync[0], polarity, sync))
    for _, polarity, sync in sorted(candidates, key=lambda candidate: candidate[0]):
        preview = _render(sync, rate)
        if preview is not None:
            preview.evidence.update({"processed_duration_s": processed_duration,
                                     "composite_sample_rate": rate, "rf_cutoff_hz": cutoff,
                                     "sync_polarity": float(polarity)})
            if capture.samples.size / capture.sample_rate > processed_duration + .001:
                preview.notes.append("Ricerca video limitata ai primi %.2f s della cattura." % processed_duration)
            if capture.demo:
                preview.notes.insert(0, "DEMO: immagini ricostruite da un segnale sintetico.")
            return preview
    return None
