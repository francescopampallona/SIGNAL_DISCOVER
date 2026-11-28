"""Bounded IQ screening for broadcast OFDM, without claiming protocol decode.

References: ETSI EN 300 401 (DAB Mode I), EN 300 744 (DVB-T), and
EN 302 755 (DVB-T2), respectively clauses for OFDM/guard intervals. A cyclic
prefix is evidence of a waveform, not an ensemble name, service or payload.
Only a real FIC/TPS/L1 decoder can confirm those. DVB-T and DVB-T2 deliberately
share the same candidate label here; their overlapping timings are ambiguous.

https://www.etsi.org/deliver/etsi_en/300400_300499/300401/02.01.01_60/en_300401v020101p.pdf
https://www.etsi.org/deliver/etsi_en/300700_300799/300744/01.06.02_60/en_300744v010602p.pdf
https://www.etsi.org/deliver/etsi_en/302700_302799/302755/01.04.01_60/en_302755v010401p.pdf
"""
from fractions import Fraction

import numpy as np
from scipy import signal

from .models import Capture


MAX_INPUT_SAMPLES = 4_000_000
MAX_DURATION_S = .35


def _channel(capture, target_rate):
    rate = float(capture.sample_rate)
    offset = float(capture.requested_hz - capture.center_hz)
    count = min(len(capture.samples), MAX_INPUT_SAMPLES, int(MAX_DURATION_S * rate))
    source = np.asarray(capture.samples[:count], dtype=np.complex64)
    if not np.isfinite(source).all():
        raise ValueError("Campioni IQ digitali non finiti.")
    # Estimate receiver DC before mixing: afterwards it becomes a tone and
    # may survive channel filtering (notably at Nyquist), raising correlation
    # at every lag and hiding the cyclic prefix. Keep the source IQ unchanged.
    dc = np.complex64(np.mean(source, dtype=np.complex128))
    mixed = np.empty(count, np.complex64)
    for first in range(0, count, 131072):
        end = min(count, first + 131072)
        phase = np.arange(first, end, dtype=np.float64) * (-2j * np.pi * offset / rate)
        mixed[first:end] = (source[first:end] - dc) * np.exp(phase)
    ratio = Fraction(int(target_rate), int(round(rate)))
    channel = signal.resample_poly(mixed, ratio.numerator, ratio.denominator)
    # Remove filter startup, which can look like an isolated DAB null.
    channel = channel[64:-64] if len(channel) > 256 else channel
    return channel, count / rate


def _width(samples, rate):
    """95%-power width after channel selection; rejects tones/ordinary FM."""
    if len(samples) < 4096:
        return 0.
    frequencies, powers = signal.welch(samples[:min(len(samples), 131072)], fs=rate,
        nperseg=4096, noverlap=2048, return_onesided=False, detrend=False)
    frequencies, powers = np.fft.fftshift(frequencies), np.fft.fftshift(powers)
    total = float(powers.sum())
    if total <= 1e-20:
        return 0.
    cumulative = np.cumsum(powers) / total
    low, high = np.searchsorted(cumulative, [.025, .975])
    return float(frequencies[min(high, len(frequencies) - 1)] - frequencies[low])


def _circular_mean(values, width):
    if width <= 1:
        return values
    padded = np.r_[values, values[:width - 1]]
    cumulative = np.r_[0., np.cumsum(padded)]
    return (cumulative[width:] - cumulative[:-width]) / width


def _cp_profile(samples, useful, guard):
    """Fold lagged complex products at the expected symbol period.

    Averaging several symbols before taking the magnitude suppresses random
    correlations. Compare the guard peak with the rest of the symbol: a CW
    carrier is correlated everywhere and therefore cannot pass this test.
    """
    useful, guard = int(round(useful)), int(round(guard))
    period = useful + guard
    symbols = (len(samples) - useful) // period
    if symbols < 12 or guard < 6:
        return dict(peak=0., background=0., excess=0., symbols=max(0, symbols))
    length = symbols * period
    a, b = samples[:length], samples[useful:useful + length]
    products = (a * b.conjugate()).reshape(symbols, period).mean(axis=0)
    energy_a = (a.real ** 2 + a.imag ** 2).reshape(symbols, period).mean(axis=0)
    energy_b = (b.real ** 2 + b.imag ** 2).reshape(symbols, period).mean(axis=0)
    window = max(4, guard // 2)
    numerator = abs(_circular_mean(products, window))
    denominator = np.sqrt(np.maximum(_circular_mean(energy_a, window), 0)
                          * np.maximum(_circular_mean(energy_b, window), 0))
    correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                            where=denominator > 1e-16)
    peak = float(min(1., np.max(correlation)))
    background = float(np.median(correlation))
    return dict(peak=peak, background=background, excess=max(0., peak - background), symbols=symbols)


def _probe(samples, rate, useful_s, guard_s):
    # Independent windows make a short accidental correlation insufficient.
    length = min(len(samples) // 2, int(.065 * rate))
    if length < int(.015 * rate):
        return dict(cp_peak=0., cp_background=0., cp_excess=0., cp_windows=0,
                    useful_symbol_us=useful_s * 1e6, guard_us=guard_s * 1e6)
    starts = sorted(set((0, (len(samples) - length) // 2, len(samples) - length)))
    checks = [_cp_profile(samples[start:start + length], useful_s * rate, guard_s * rate)
              for start in starts]
    reliable = [check for check in checks if check["peak"] >= .35
                and check["excess"] >= .25 and check["background"] <= .25]
    return dict(cp_peak=float(np.median([check["peak"] for check in checks])),
                cp_background=float(np.median([check["background"] for check in checks])),
                cp_excess=float(np.median([check["excess"] for check in checks])),
                cp_windows=len(reliable), useful_symbol_us=useful_s * 1e6,
                guard_us=guard_s * 1e6)


def _dab_nulls(samples, rate):
    block = max(1, int(round(rate * .0001)))
    size = len(samples) // block
    if size < 100:
        return dict(null_period_verified=False, null_count=0, null_depth_db=0.)
    source = samples[:size * block].reshape(size, block)
    powers = np.mean(source.real ** 2 + source.imag ** 2, axis=1)
    baseline = float(np.median(powers))
    if baseline < 1e-16:
        return dict(null_period_verified=False, null_count=0, null_depth_db=0.)
    quiet = powers < baseline * .4
    transitions = np.diff(np.r_[False, quiet, False].astype(np.int8))
    starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    step = block / rate
    valid = [(start, end) for start, end in zip(starts, ends)
             if .00075 <= (end - start) * step <= .0018]
    centers = np.array([(start + end) * step / 2 for start, end in valid])
    periodic = bool(len(centers) >= 2 and np.any(abs(np.diff(centers) - .096) < .0004))
    lowest = min((float(np.mean(powers[start:end])) for start, end in valid), default=baseline)
    return dict(null_period_verified=periodic, null_count=len(valid),
                null_depth_db=float(10 * np.log10(baseline / max(lowest, 1e-20))))


def _tv_modes():
    # Elementary period for an 8-MHz DVB channel is 7/64 microseconds.
    # DVB-T 2K/8K and DVB-T2 permitted combinations (EN 302 755 table 67).
    for fft in (1024, 2048, 4096, 8192, 16384, 32768):
        guards = (1 / 16, 1 / 8, 1 / 4) if fft == 1024 else (1 / 32, 1 / 16, 1 / 8, 1 / 4)
        if fft >= 8192:
            guards = (1 / 128, 1 / 32, 1 / 16, 19 / 256, 1 / 8, 19 / 128)
            if fft != 32768:
                guards += (1 / 4,)
        useful = fft * 7 / 64e6
        for fraction in guards:
            yield useful, useful * fraction


def inspect_digital(capture: Capture, standard_hint="auto") -> dict:
    """Return JSON-safe waveform evidence; never confirms broadcast services.

    ``standard_hint`` is DAB, DVB (also DVB-T/DVB-T2), or auto. It selects
    timing hypotheses, not the answer. Source IQ must be contiguous; gaps
    cannot be treated as valid nulls. Processing is capped at .35 s/4M IQ.
    """
    hint = str(standard_hint).strip().upper()
    if hint in ("DVB-T", "DVB-T2", "TV"):
        hint = "DVB"
    if hint not in ("AUTO", "DAB", "DVB"):
        raise ValueError("Profilo digitale consentito: DAB, DVB oppure auto.")
    if (not np.isfinite(capture.sample_rate) or capture.sample_rate < 2_000_000
            or not np.isfinite(capture.requested_hz) or not np.isfinite(capture.center_hz)):
        raise ValueError("Per la ricerca OFDM occorrono IQ a frequenza nota e almeno 2 MS/s.")
    if np.asarray(capture.samples).ndim != 1 or not np.iscomplexobj(capture.samples):
        raise ValueError("Servono campioni IQ complessi monodimensionali.")
    if abs(capture.requested_hz - capture.center_hz) >= capture.sample_rate / 2:
        raise ValueError("La frequenza richiesta è fuori dalla banda IQ acquisita.")
    result = dict(detected=False, hypothesis="Nessun multiplex digitale riconosciuto",
                  standard_candidate=None, confidence="bassa", decoder_confirmed=False,
                  frequency_hz=float(capture.requested_hz), demo=bool(capture.demo),
                  metrics={}, notes=["Stima della forma d’onda: nessuna decodifica di servizi, nomi o contenuti."])
    if len(capture.samples) < .04 * capture.sample_rate:
        result["notes"].append("Acquisizione troppo breve per verificare i simboli OFDM.")
        return result
    candidates = []
    for mode, rate in (("DAB", 2048000), ("DVB", 2000000)):
        if hint not in ("AUTO", mode):
            continue
        channel, duration = _channel(capture, rate)
        width = _width(channel, rate)
        metrics = dict(analyzed_duration_s=float(duration), analysis_sample_rate=rate,
                       channel_power=float(np.mean(abs(channel) ** 2)),
                       analyzed_width_hz=width)
        if mode == "DAB":
            metrics.update(_probe(channel, rate, .001, 504 / 2048000))
            metrics.update(_dab_nulls(channel, rate))
            found = metrics["cp_windows"] >= 2 and width >= 600000
        else:
            probes = [_probe(channel, rate, useful, guard) for useful, guard in _tv_modes()]
            best = max(probes, key=lambda probe: (probe["cp_windows"], probe["cp_excess"]))
            metrics.update(best)
            found = metrics["cp_windows"] >= 2 and width >= 1000000
        candidates.append((found, mode, metrics))
    found, mode, metrics = max(candidates, key=lambda item: (item[0], item[2]["cp_excess"]))
    result["metrics"] = metrics
    if found:
        result["detected"] = True
        result["standard_candidate"] = mode
        if mode == "DAB":
            result["hypothesis"] = "DAB/DAB+ possibile (OFDM Mode I)"
            result["confidence"] = "media" if metrics["null_period_verified"] else "bassa"
            result["notes"].append("Prefisso ciclico compatibile con Mode I; il decoder FIC deve confermare il multiplex.")
            if not metrics["null_period_verified"]:
                result["notes"].append("Periodicità del simbolo nullo a 96 ms non verificata.")
        else:
            result["hypothesis"] = "OFDM compatibile con DVB-T/T2"
            result["confidence"] = "bassa"
            result["notes"].append("Il prefisso ciclico non distingue DVB-T da DVB-T2: occorre decodificare TPS o P1/L1.")
    if abs(capture.requested_hz - capture.center_hz) + (800000 if mode == "DAB" else 4000000) > capture.sample_rate / 2:
        result["notes"].append("Il canale completo supera la banda IQ acquisita; ricezione e decodifica possono essere incomplete.")
    if capture.demo:
        result["notes"].insert(0, "DEMO: campioni sintetici, nessuna trasmissione ricevuta via antenna.")
    return result


def make_demo_capture(frequency_hz, standard="DAB", duration_s=.30, sample_rate=8000000) -> Capture:
    """Deterministic OFDM fixture, with no real service names or encoded audio.

    Used to exercise the digital-search UI only. It is intentionally not a
    decodable DAB/DVB broadcast and must always remain labelled DEMO.
    """
    standard = str(standard).upper()
    if standard not in ("DAB", "DVB", "DVB-T", "DVB-T2"):
        raise ValueError("Profilo demo digitale non valido.")
    if not .04 <= duration_s <= MAX_DURATION_S or sample_rate < 2_048_000:
        raise ValueError("Demo digitale: 0,04–0,35 secondi e almeno 2,048 MS/s.")
    rng = np.random.default_rng(6427)
    if standard == "DAB":
        rate, useful, guard, carriers = 2048000, 2048, 504, 1536
    else:
        # At 8 MS/s DVB-T 8K useful duration is 7168 samples, with GI 1/8.
        rate, useful, guard, carriers = 8000000, 7168, 896, 6600
    parts, count = [], 0
    symbols = 0
    needed = int(duration_s * rate)
    while count < needed:
        if standard == "DAB" and symbols % 76 == 0:
            parts.append(np.zeros(2656, np.complex64))
            count += 2656
        spectrum = np.zeros(useful, np.complex64)
        values = rng.choice((-1., 1.), (2, carriers))
        qpsk = (values[0] + 1j * values[1]) / np.sqrt(2)
        half = carriers // 2
        spectrum[1:half + 1] = qpsk[:half]
        spectrum[-half:] = qpsk[half:]
        time = (np.fft.ifft(spectrum) * useful / np.sqrt(carriers)).astype(np.complex64)
        parts.append(np.r_[time[-guard:], time])
        count += useful + guard
        symbols += 1
    iq = np.concatenate(parts)[:needed]
    ratio = Fraction(int(sample_rate), rate)
    iq = signal.resample_poly(iq, ratio.numerator, ratio.denominator).astype(np.complex64)
    iq *= .15
    iq += .003 * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    # Mirror the backend's Fs/4-offset tuning, without hardware access.
    oscillator = np.asarray([1, -1j, -1, 1j], np.complex64)
    for index in range(4):
        iq[index::4] *= oscillator[index]
    return Capture(iq, int(sample_rate), frequency_hz + sample_rate / 4,
                   float(frequency_hz), demo=True,
                   notes=["OFDM sintetico per la ricerca; nessun servizio audio/video codificato."])
