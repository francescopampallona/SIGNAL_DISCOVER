"""Evidence from an FM multiplex, independent of the RF frequency allocation.

A 19-kHz pilot is a property of the demodulated waveform, not proof inferred
from being tuned to the broadcast band. Reference: ITU-R BS.450-4, section 2.2,
https://www.itu.int/rec/R-REC-BS.450-4-201910-I .
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import signal


@dataclass
class BroadcastEvidence:
    stereo_pilot: bool
    mono_evidence: bool
    metrics: Dict[str, float]


def _pilot_measure(values: np.ndarray, rate: float):
    nperseg = min(16_384, values.size)
    frequencies, density = signal.welch(values, fs=rate, nperseg=nperseg,
                                         noverlap=nperseg // 2, detrend="constant")
    search = (frequencies >= 18_850) & (frequencies <= 19_150)
    guards = ((frequencies >= 17_000) & (frequencies <= 18_500)) | (
        (frequencies >= 19_500) & (frequencies <= 21_000))
    if not search.any() or not guards.any():
        return 0., 0., 0., frequencies, density
    index = np.flatnonzero(search)[np.argmax(density[search])]
    floor = max(float(np.median(density[guards])), 1e-20)
    contrast = float(10 * np.log10(max(float(density[index]), 1e-20) / floor))
    # Integrate the narrow line including Hann main-lobe bins, after removing
    # the local noise pedestal. This estimates discriminator deviation in Hz.
    line = abs(frequencies - frequencies[index]) <= max(100., rate / nperseg * 2)
    power = float(np.maximum(density[line] - floor, 0).sum() * rate / nperseg)
    return float(frequencies[index]), contrast, float(np.sqrt(power)), frequencies, density


def measure_broadcast_fm(channel: np.ndarray, sample_rate: float) -> BroadcastEvidence:
    """Inspect target-centred complex IQ with a fixed 200-kHz RF channel.

    The input must contain at least +/-120 kHz around the desired carrier.
    RF filtering is intentionally unrelated to a quiet sweep's occupied width.
    No stereo audio decoding or RDS parsing is performed here.
    """
    source = np.asarray(channel)
    rate = float(sample_rate)
    if source.ndim != 1 or source.size < 4096 or rate < 280_000:
        return BroadcastEvidence(False, False, {})
    down = max(1, int(rate // 400_000))
    if down > 1:
        source = signal.resample_poly(source, 1, down, window=("kaiser", 8.6))
        rate /= down
    # Smooth cutoff rather than a narrow occupied-band-derived filter. A
    # broadcast FM transmission may briefly occupy only a small part of this.
    source = signal.sosfilt(signal.butter(8, 100_000., fs=rate, output="sos"), source)
    trim = min(source.size // 8, int(rate * .003))
    source = source[trim:]
    if source.size < 4096 or source.size / rate < .04:
        return BroadcastEvidence(False, False, {})
    amplitude = abs(source)
    mean_amplitude = max(float(amplitude.mean()), 1e-20)
    env_cv = float(amplitude.std() / mean_amplitude)
    baseband = np.angle(source[1:] * np.conj(source[:-1])) * rate / (2 * np.pi)
    low, high = np.percentile(baseband, [1, 99])
    interior = baseband[(baseband >= low) & (baseband <= high)]
    carrier_offset = float(interior.mean()) if interior.size else 0.
    baseband -= carrier_offset
    pilot_hz, pilot_db, pilot_rms, frequencies, density = _pilot_measure(baseband, rate)
    stable = 0
    # Independent halves reject accidental single-window spectral peaks.
    for part in np.array_split(baseband, 2):
        line_hz, contrast, rms, _, _ = _pilot_measure(part, rate)
        if contrast >= 7 and abs(line_hz - 19_000) <= 150 and rms >= 400:
            stable += 1
    audio = (frequencies >= 300) & (frequencies <= 15_000)
    noise = (frequencies >= 65_000) & (frequencies <= 95_000)
    audio_density = float(np.mean(density[audio]))
    noise_density = max(float(np.mean(density[noise])), 1e-20)
    audio_noise_db = float(10 * np.log10(max(audio_density, 1e-20) / noise_density))
    audio_rms = float(np.sqrt(np.sum(density[audio]) * (frequencies[1] - frequencies[0])))
    deviation95 = float(np.percentile(abs(baseband), 95))
    stereo = bool(pilot_db >= 10 and 500 <= pilot_rms <= 12_000 and stable == 2
                  and abs(carrier_offset) < 70_000 and env_cv < .62)
    # Mono has no unique pilot, therefore this remains a low-confidence
    # hypothesis, and the caller must preserve stronger ASK/PSK/FSK evidence.
    mono = bool(not stereo and env_cv < .35 and audio_noise_db >= 9
                and 1_000 <= audio_rms <= 50_000 and 4_000 <= deviation95 <= 95_000
                and abs(carrier_offset) < 70_000)
    metrics = {
        "fm_pilot_frequency_hz": pilot_hz, "fm_pilot_contrast_db": pilot_db,
        "fm_pilot_rms_deviation_hz": pilot_rms, "fm_pilot_stable_halves": float(stable),
        "fm_pilot_detected": float(stereo), "fm_audio_to_highband_db": audio_noise_db,
        "fm_audio_rms_deviation_hz": audio_rms, "fm_deviation_p95_hz": deviation95,
        "fm_channel_envelope_cv": env_cv, "fm_channel_bandwidth_hz": 200_000.,
        "fm_carrier_offset_hz": carrier_offset,
    }
    return BroadcastEvidence(stereo, mono, metrics)
