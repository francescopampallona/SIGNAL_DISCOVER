"""Bounded AM/FM audio previews from IQ, without a speech/music assertion.

The FM discriminator follows arg(x[n] * conj(x[n-1])) * Fs/(2*pi).
References: https://wiki.gnuradio.org/index.php/Quadrature_Demod
and https://wiki.gnuradio.org/index.php/FM_Deemphasis (50 us European setting).
No protocol decoder or encryption inference is performed in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import wave

import numpy as np
from scipy import signal

from .models import Capture
from .broadcast_fm import measure_broadcast_fm


@dataclass
class AudioPreview:
    samples: np.ndarray
    sample_rate: int
    mode: str
    confidence: str
    notes: List[str]
    evidence: Dict[str, float]


def _channel(capture: Capture, bandwidth_hint_hz: float, output_rate: int):
    source = np.asarray(capture.samples)
    rate = float(capture.sample_rate)
    if source.ndim != 1 or source.size < 4096 or not np.iscomplexobj(source):
        raise ValueError("Servono almeno 4096 campioni IQ complessi per l’anteprima audio.")
    if not math.isfinite(rate) or rate < 16_000 or int(rate) != rate:
        raise ValueError("Frequenza di campionamento IQ non valida.")
    if not isinstance(output_rate, (int, np.integer)) or not 8_000 <= output_rate <= 250_000:
        raise ValueError("Frequenza di uscita consentita: 8000–250000 Hz.")
    if not math.isfinite(bandwidth_hint_hz) or bandwidth_hint_hz <= 0:
        raise ValueError("Banda indicativa non valida.")
    if not np.isfinite([capture.center_hz, capture.requested_hz]).all():
        raise ValueError("Frequenze IQ non valide.")
    offset = float(capture.requested_hz - capture.center_hz)
    room = rate / 2 - abs(offset)
    if room <= 8_000:
        raise ValueError("La frequenza selezionata è fuori dalla banda utile per l’audio.")
    half_band = min(max(float(bandwidth_hint_hz) * .65, 12_000.), 150_000., room * .8, rate * .4)
    wanted_rate = max(output_rate * 2.5, half_band * 2.6)
    down = max(1, int(rate // wanted_rate))
    channel_rate = rate / down
    count = (source.size + down - 1) // down
    channel = np.empty(count, dtype=np.complex64)
    core_size = max(down, 262_144 // down * down)
    margin = down * 20
    clipped = 0
    peak_component = 0.
    for start in range(0, source.size, core_size):
        end = min(source.size, start + core_size)
        core = source[start:end]
        if not np.isfinite(core).all():
            raise ValueError("I campioni IQ contengono valori non finiti.")
        peak_component = max(peak_component, float(np.max(abs(core.real))), float(np.max(abs(core.imag))))
        clipped += int(np.count_nonzero((abs(core.real) >= .985) | (abs(core.imag) >= .985)))
        left, right = max(0, start - margin), min(source.size, end + margin)
        phase = np.arange(left, right, dtype=np.float64) * (-2 * np.pi * offset / rate)
        mixed = (source[left:right] * np.exp(1j * phase)).astype(np.complex64)
        resampled = signal.resample_poly(mixed, 1, down, window=("kaiser", 8.6)) if down > 1 else mixed
        first, stop = start // down, (end + down - 1) // down
        local = (start - left) // down
        channel[first:stop] = resampled[local:local + stop - first]
    # The first decimation rejects frequencies outside its new Nyquist band;
    # this second filter isolates the selected emission inside that band.
    sos = signal.butter(6, half_band, fs=channel_rate, output="sos")
    channel = signal.sosfilt(sos, channel).astype(np.complex64)
    trim = min(channel.size // 8, max(16, int(channel_rate * .003)))
    channel = channel[trim:]
    if channel.size < 512:
        raise ValueError("Acquisizione troppo breve per ricavare un’anteprima audio.")
    amplitude = np.abs(channel)
    mean = float(np.mean(amplitude))
    if mean < 1e-12:
        contrast, env_cv = 0., 0.
    else:
        env_cv = float(np.std(amplitude) / mean)
        nperseg = min(4096, channel.size)
        frequencies, psd = signal.welch(channel, fs=channel_rate, nperseg=nperseg,
                                       return_onesided=False, detrend=False)
        interior = psd[abs(frequencies) < half_band * .8]
        floor = max(float(np.percentile(interior, 30)), 1e-25)
        contrast = float(10 * np.log10(max(float(np.max(interior)), 1e-25) / floor))
    evidence = {"spectral_peak_over_floor_db": contrast, "envelope_cv": env_cv,
                "clipped_fraction": clipped / source.size, "peak_component_fs": peak_component,
                "channel_sample_rate": channel_rate, "channel_bandwidth_hz": 2 * half_band,
                "channel_mean_amplitude": mean, "capture_duration_s": source.size / rate}
    return channel, channel_rate, down, evidence


def _to_rate(values, source_rate: int, down: int, output_rate: int):
    # channel_rate is source_rate/down, so this rational ratio is exact even
    # when an integer RF decimation gives a non-integer intermediate rate.
    divisor = math.gcd(int(source_rate), int(output_rate * down))
    up, decimate = int(output_rate * down // divisor), int(source_rate // divisor)
    result = signal.resample_poly(values, up, decimate, window=("kaiser", 8.6))
    return result.astype(np.float32, copy=False)


def _discriminate(channel, channel_rate):
    result = np.angle(channel[1:] * np.conj(channel[:-1])).astype(np.float32)
    result *= channel_rate / (2 * np.pi)
    # The target can be slightly off-centre. Removing its constant offset does
    # not remove AFSK tones or apply broadcast de-emphasis.
    result -= np.median(result)
    return result


def fm_baseband(capture: Capture, bandwidth_hint_hz: float = 100_000.,
                output_rate: int = 48_000) -> Tuple[np.ndarray, int]:
    """Return raw FM discriminator output in Hz, ready for protocol decoders.

    Only anti-alias filtering required by resampling is applied; there is no
    15-kHz audio filter and no de-emphasis. This function does not identify FM,
    AFSK, a payload type, or a valid packet by itself.
    """
    channel, rate, down, _ = _channel(capture, bandwidth_hint_hz, output_rate)
    values = _discriminate(channel, rate)
    return _to_rate(values, capture.sample_rate, down, output_rate), int(output_rate)


def demodulate_audio(capture: Capture, family: str,
                     bandwidth_hint_hz: float = 100_000.) -> Optional[AudioPreview]:
    """Produce a cautious audible preview for an already estimated AM/FM family.

    A preview is an attempted demodulation, not evidence of human voice/music.
    Silence, an unmodulated carrier, noise-only input and heavy ADC clipping do
    not get normalized into a loud artificial preview.
    """
    family = family.strip().upper()
    if family not in ("AM", "FM"):
        return None
    output_rate = 48_000
    channel, rate, down, evidence = _channel(capture, bandwidth_hint_hz, output_rate)
    pilot_verified = False
    if (family == "FM" and 87_500_000 <= capture.requested_hz <= 108_000_000
            and bandwidth_hint_hz >= 80_000):
        broadcast = measure_broadcast_fm(channel, rate)
        evidence.update(broadcast.metrics)
        pilot_verified = broadcast.stereo_pilot
    if (evidence["peak_component_fs"] < 1e-7 or evidence["clipped_fraction"] > .02
            or (evidence["spectral_peak_over_floor_db"] < 4 and not pilot_verified)):
        return None
    if family == "AM":
        baseband = np.abs(channel)
        baseband -= np.mean(baseband)
        scale = max(evidence["channel_mean_amplitude"], 1e-12)
        baseband /= scale
        cutoff, mode = 5000., "Audio AM (possibile)"
    else:
        if evidence["envelope_cv"] > .48 and not pilot_verified:
            return None
        if pilot_verified:
            # Keep the same complete broadcast channel used for verification;
            # extra adjacent-channel noise must not dominate the discriminator.
            channel = signal.sosfilt(signal.butter(8, 100_000., fs=rate, output="sos"), channel)
        baseband = _discriminate(channel, rate)
        wide = bandwidth_hint_hz >= 80_000
        cutoff = 15_000. if wide else 4_000.
        mode = "Audio FM larga (possibile)" if wide else "Audio FM stretta (possibile)"
    samples = _to_rate(baseband, capture.sample_rate, down, output_rate)
    samples = signal.sosfilt(signal.butter(5, [50., cutoff], btype="bandpass", fs=output_rate, output="sos"), samples)
    notes = ["Anteprima demodulata: può contenere voce, musica, toni, dati o rumore; il contenuto non è identificato semanticamente."]
    if family == "FM" and bandwidth_hint_hz >= 80_000:
        b, a = signal.bilinear([1.], [50e-6, 1.], fs=output_rate)
        samples = signal.lfilter(b, a, samples)
        notes.append("Anteprima FM mono, filtro a 15 kHz e de-enfasi di 50 µs. Per lo stereo avvia l’ascolto live.")
        if pilot_verified:
            notes.append("Pilota stereo a 19 kHz verificato nel multiplex; l'anteprima riproduce il canale mono.")
    elif family == "FM":
        notes.append("Tentativo FM stretta, banda audio 50–4000 Hz, senza de-enfasi broadcast.")
    else:
        notes.append("Rivelatore d’inviluppo AM, banda audio 50–5000 Hz.")
    # Discard filter startup, avoiding an audible click or a spurious transient
    # that would otherwise make a silent carrier appear to have content.
    trim = min(samples.size // 8, int(output_rate * .015))
    samples = samples[trim:]
    if samples.size < 256:
        return None
    samples -= np.mean(samples)
    rms = float(np.sqrt(np.mean(samples ** 2)))
    evidence["demodulated_rms"] = rms
    if rms < (3. if family == "FM" else .001):
        return None
    peak = float(np.max(abs(samples)))
    samples = (samples * min(.5 / max(peak, 1e-12), .12 / rms)).astype(np.float32)
    fade = min(480, samples.size // 10)
    if fade:
        ramp = np.linspace(0., 1., fade, dtype=np.float32)
        samples[:fade] *= ramp
        samples[-fade:] *= ramp[::-1]
    if bandwidth_hint_hz > 300_000:
        notes.append("Anteprima limitata al canale centrale di 300 kHz: una modulazione più larga potrebbe essere troncata.")
    if capture.demo:
        notes.insert(0, "DEMO: audio ricavato da campioni sintetici.")
    evidence["audio_duration_s"] = samples.size / output_rate
    return AudioPreview(samples=samples, sample_rate=output_rate, mode=mode,
                        confidence="media" if pilot_verified else "bassa", notes=notes, evidence=evidence)


def write_wav(path, preview: AudioPreview, volume: float = .25) -> None:
    """Write bounded mono PCM16, without starting a player or changing volume."""
    samples = np.asarray(preview.samples)
    if samples.ndim != 1 or not samples.size or np.iscomplexobj(samples) or not np.isfinite(samples).all():
        raise ValueError("Campioni audio non validi.")
    if not math.isfinite(volume) or not 0 <= volume <= 1:
        raise ValueError("Volume consentito: 0–1.")
    if not isinstance(preview.sample_rate, (int, np.integer)) or not 8_000 <= preview.sample_rate <= 192_000:
        raise ValueError("Frequenza audio non valida.")
    pcm = np.rint(np.clip(samples, -1., 1.) * volume * 32767).astype("<i2")
    with wave.open(str(Path(path)), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(preview.sample_rate))
        handle.writeframes(pcm.tobytes())
