"""Streaming RDS (57 kHz) reception from an unfiltered, real FM multiplex.

Only complete, CRC-verified A/B/C(or C')/D groups enter the text decoder.
No correction of damaged bits or guesses from station/frequency databases.
Squaring recovers BPSK carrier frequency/phase, followed by an RRC biphase
matched filter and differential detection. Short overlapping timing searches
tolerate receiver clock error without a stereo pilot. Filters, sample phase
and message assembly survive chunk edges.

Protocol references: EN 50067/IEC 62106, as documented by the maintainers of
https://github.com/bastibl/gr-rds/blob/maint-3.10/lib/constants.h
https://github.com/bastibl/gr-rds/blob/maint-3.10/lib/decoder_impl.cc
https://github.com/windytan/redsea/blob/master/src/text/rdsstring.cc
These are protocol references; the receiver below is an independent NumPy/
SciPy implementation. RDS text uses the basic G0 alphabet (not Latin-1).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal


_OFFSETS = (0x0FC, 0x198, 0x168, 0x1B4, 0x350)
_BIT_RATE = 1187.5
_POLYNOMIAL = 0x5B9


def _make_crc_table() -> np.ndarray:
    """Polynomial remainder of the 16 information bits followed by 10 zeros."""
    values = np.arange(65536, dtype=np.uint32) << 10
    for power in range(25, 9, -1):
        values ^= np.where(values & (1 << power),
                           _POLYNOMIAL << (power - 10), 0).astype(np.uint32)
    return values.astype(np.uint16)


_CRC = _make_crc_table()

# IEC basic G0 character repertoire, code points 0x80..0xff. Control characters
# are never passed through to the GUI; unsupported switching codes become '�'.
_EXTENDED = (
    "áàéèíìóòúùÑÇŞβ¡Ĳ"
    "âäêëîïôöûüñçşǧıĳ"
    "ªα©‰Ǧěňőπ€£$←↑→↓"
    "º¹²³±İńűµ¿÷°¼½¾§"
    "ÁÀÉÈÍÌÓÒÚÙŘČŠŽÐĿ"
    "ÂÄÊËÎÏÔÖÛÜřčšžđŀ"
    "ÃÅÆŒŷÝÕØÞŊŔĆŚŹŦð"
    "ãåæœŵýõøþŋŕćśźŧ "
)


def _text(raw: bytes) -> str:
    result = []
    special = {0x24: "¤", 0x5E: "―", 0x60: "‖", 0x7E: "¯"}
    for code in raw:
        if code == 0x0D:
            break
        if code in (0, 0x0A, 0x0B, 0x1F, 0x7F):
            result.append(" ")
        elif code < 0x20:
            result.append("�")
        elif code < 0x80:
            result.append(special.get(code, chr(code)))
        else:
            result.append(_EXTENDED[code - 0x80])
    return "".join(result).strip()


class _RepeatedText:
    """Publish two matching complete receptions, never a partial text buffer.

    An entire second reception is required so receiving the same physical
    segment twice cannot confirm a mixture assembled across a text change.
    Reordered/repeated segments are permitted; contradictory partial cycles
    restart assembly. RadioText additionally has the broadcaster's A/B flag.
    """
    def __init__(self, segments: int, terminator: bool = False):
        self.segments = segments
        self.terminator = terminator
        self.parts: Dict[int, bytes] = {}
        self.candidate: Optional[bytes] = None
        self.value: Optional[str] = None

    def add(self, address: int, data: bytes) -> None:
        if address in self.parts and self.parts[address] != data:
            self.parts.clear()
            self.candidate = None
        self.parts[address] = data
        assembled = bytearray()
        complete = False
        for index in range(self.segments):
            if index not in self.parts:
                return
            assembled.extend(self.parts[index])
            if self.terminator and 0x0D in self.parts[index]:
                complete = True
                break
        else:
            complete = True
        if not complete:
            return
        raw = bytes(assembled)
        if self.terminator:
            raw = raw.split(b"\r", 1)[0]
        if raw == self.candidate:
            self.value = _text(raw) or None
        self.candidate = raw
        self.parts.clear()


def _groups_from_bits(bits: np.ndarray) -> List[Tuple[int, Tuple[int, ...]]]:
    """Search all bit alignments, requiring all four offset-protected blocks."""
    count = bits.size - 25
    if count < 79:
        return []
    words = np.zeros(count, dtype=np.uint32)
    for bit in range(26):
        words = (words << 1) | bits[bit:bit + count]
    data = words >> 10
    checks = (words & 0x3FF) ^ _CRC[data]
    starts = np.flatnonzero(checks[:count - 78] == _OFFSETS[0])
    results = []
    for start in starts:
        start = int(start)
        if checks[start + 26] != _OFFSETS[1] or checks[start + 78] != _OFFSETS[3]:
            continue
        version_b = bool(int(data[start + 26]) & 0x0800)
        offset_c = _OFFSETS[4] if version_b else _OFFSETS[2]
        if checks[start + 52] != offset_c:
            continue
        group = tuple(int(data[start + block * 26]) for block in range(4))
        # In every version-B group C' repeats the Programme Identification.
        if version_b and group[0] != group[2]:
            continue
        results.append((start, group))
    return results


class RDSDecoder:
    """Receive RDS from consecutive real FM-MPX chunks, before de-emphasis.

    ``process`` returns an independent snapshot. ``pi`` is a four-digit hex
    string or None; PS/RadioText remain None until repeated complete reception.
    The same instance must be fed contiguous samples at its configured rate.
    Call ``reset`` after retuning, lost samples, or other discontinuities.

    A bounded 1.2-second baseband buffer is searched every 0.8 seconds. For a
    live audio application call this in a separate worker: a timing search
    takes longer than ordinary filter-only calls. No audio output is altered.
    """
    def __init__(self, sample_rate: int = 400000):
        if (not isinstance(sample_rate, (int, np.integer))
                or not 128000 <= sample_rate <= 2400000):
            raise ValueError("RDS richiede MPX reale a 128000–2400000 campioni/s.")
        self.sample_rate = int(sample_rate)
        self._decimation = max(1, self.sample_rate // 10000)
        self._baseband_rate = self.sample_rate / self._decimation
        self._filter = signal.butter(6, 3800, fs=self.sample_rate, output="sos")
        chip_samples = self._baseband_rate / (2 * _BIT_RATE)
        pulse_time = np.arange(-int(5 * chip_samples), int(5 * chip_samples) + 1) / chip_samples
        denominator = np.pi * (1 - 16 * pulse_time ** 2)
        self._matched = np.divide(4 * np.cos(2 * np.pi * pulse_time), denominator,
                                  out=np.ones_like(pulse_time), where=np.abs(denominator) > 1e-10)
        self._matched /= np.sqrt(np.sum(self._matched ** 2))
        self._window = int(round(1.2 * self._baseband_rate))
        self._hop = int(round(0.8 * self._baseband_rate))
        self.reset()

    def reset(self) -> None:
        self._filter_state = np.zeros((self._filter.shape[0], 2), dtype=np.complex128)
        self._input_count = 0
        self._buffer_start = 0
        self._buffer = np.empty(0, dtype=np.complex128)
        self._groups = 0
        self._last_group_time: Optional[float] = None
        self._recent = deque(maxlen=100)
        self._timing_rate = _BIT_RATE
        self._clear_metadata()

    def _clear_metadata(self) -> None:
        self._pi: Optional[int] = None
        self._ps = _RepeatedText(4)
        self._rt = _RepeatedText(16, terminator=True)
        self._rt_mode: Optional[Tuple[bool, int]] = None

    def _accept_group(self, group: Tuple[int, ...], when: float) -> None:
        a, b, c, d = group
        if self._pi != a:
            self._clear_metadata()
            self._pi = a
        self._groups += 1
        self._last_group_time = when
        group_type = b >> 12
        version_b = bool(b & 0x0800)
        if group_type == 0:
            self._ps.add(b & 3, d.to_bytes(2, "big"))
        elif group_type == 2:
            mode = (version_b, (b >> 4) & 1)
            if mode != self._rt_mode:
                self._rt = _RepeatedText(16, terminator=True)
                self._rt_mode = mode
            content = d.to_bytes(2, "big")
            if not version_b:
                content = c.to_bytes(2, "big") + content
            self._rt.add(b & 15, content)

    def _search_window(self, samples: np.ndarray) -> None:
        if float(np.mean(np.abs(samples) ** 2)) < 1e-16:
            return
        # Squaring removes the BPSK sign. Its narrow spectral line recovers
        # carrier frequency and phase even when differential detection alone
        # would combine too much quadrature noise. Fall back to complex
        # differential detection if there is no credible carrier estimate.
        squared = samples * samples
        nfft = 1 << (samples.size * 4 - 1).bit_length()
        spectrum = np.abs(np.fft.fft(squared * np.hanning(samples.size), n=nfft)) ** 2
        frequency = np.fft.fftfreq(nfft, 1 / self._baseband_rate)
        region = np.flatnonzero(np.abs(frequency) < 200)
        peak = int(region[np.argmax(spectrum[region])])
        if spectrum[peak] > 12 * float(np.median(spectrum[region])):
            left, middle, right = np.log(np.maximum(spectrum[(peak + np.arange(-1, 2)) % nfft], 1e-30))
            delta = float(np.clip(0.5 * (left - right) / (left - 2 * middle + right), -0.5, 0.5))
            carrier = (frequency[peak] + delta * self._baseband_rate / nfft) / 2
            time = np.arange(samples.size) / self._baseband_rate
            corrected = samples * np.exp(-2j * np.pi * carrier * time)
            phase = 0.5 * np.angle(np.mean(corrected * corrected))
            samples = (corrected * np.exp(-1j * phase)).real
        # The RDS transmitter shapes 2375-chip/s biphase pulses with a
        # root-raised-cosine response (rolloff 1). Match that pulse before
        # subtracting the two opposite chips belonging to each data bit.
        matched = signal.convolve(samples, self._matched, mode="same")
        grid = np.arange(matched.size)
        found = []
        # At most +/-126 ppm over a window; overlap reacquires the bit clock
        # instead of accumulating sample-clock error over a long live stream.
        for rate in (_BIT_RATE, _BIT_RATE - 0.15, _BIT_RATE + 0.15):
            period = self._baseband_rate / rate
            for fraction in np.arange(24) / 24.0:
                boundaries = np.arange(fraction * period,
                                       samples.size - period, period)
                if boundaries.size < 106:
                    continue
                symbols = (np.interp(boundaries + period / 4, grid, matched)
                           - np.interp(boundaries + 3 * period / 4, grid, matched))
                products = symbols[1:] * np.conjugate(symbols[:-1])
                bits = (products.real < 0).astype(np.uint8)
                groups = _groups_from_bits(bits)
                for index, group in groups:
                    when = float((self._buffer_start + boundaries[index + 1]) / self._baseband_rate)
                    # Used only to choose among timing candidates; acceptance
                    # is exclusively the four CRCs, never this signal metric.
                    strength = float(np.mean(np.abs(products[index:index + 104].real)))
                    found.append((when, group, strength, rate))
        # One physical group must not count as repeated confirmation when it
        # was recovered by multiple phases/rates or overlapping windows.
        found.sort(key=lambda item: item[0])
        unique = []
        for item in found:
            if unique and abs(item[0] - unique[-1][0]) < 0.005:
                if item[2] > unique[-1][2]:
                    unique[-1] = item
            else:
                unique.append(item)
        for when, group, _strength, rate in unique:
            if any(abs(when - past_time) < 0.005 for past_time in self._recent):
                continue
            if self._last_group_time is not None and when < self._last_group_time:
                continue
            self._recent.append(when)
            self._timing_rate = rate
            self._accept_group(group, when)

    def snapshot(self) -> dict:
        now = self._input_count / self.sample_rate
        age = None if self._last_group_time is None else max(0.0, now - self._last_group_time)
        synced = age is not None and age <= 3.0
        return {
            "pi": f"{self._pi:04X}" if synced and self._pi is not None else None,
            "station_name": self._ps.value if synced else None,
            "radio_text": self._rt.value if synced else None,
            "synced": synced,
            "groups": self._groups,
            "valid_blocks": self._groups * 4,
            "status": "synchronized" if synced else ("lost_sync" if self._groups else "searching"),
            "last_group_age_s": None if age is None else round(age, 3),
            "sample_rate": self.sample_rate,
            "bit_rate": self._timing_rate if synced else None,
        }

    def process(self, mpx: np.ndarray) -> dict:
        source = np.asarray(mpx)
        if source.ndim != 1 or np.iscomplexobj(source) or source.dtype.kind not in "fiu":
            raise ValueError("RDS richiede un array monodimensionale MPX reale.")
        # Small internal pieces bound memory even when processing a large file.
        for start in range(0, source.size, 65536):
            chunk = np.asarray(source[start:start + 65536], dtype=np.float64)
            if not np.all(np.isfinite(chunk)):
                self.reset()
                raise ValueError("MPX contiene campioni non finiti; decoder RDS azzerato.")
            count = self._input_count
            # Phase is reduced modulo the exact integer sampling rate before
            # conversion to float, preserving precision during long sessions.
            positions = np.arange(chunk.size, dtype=np.int64) + count
            phases = (positions % self.sample_rate) * (-2j * math.pi * 57000 / self.sample_rate)
            mixed = chunk * np.exp(phases)
            filtered, self._filter_state = signal.sosfilt(
                self._filter, mixed, zi=self._filter_state)
            offset = (-count) % self._decimation
            baseband = filtered[offset::self._decimation]
            self._input_count += chunk.size
            self._buffer = np.concatenate((self._buffer, baseband))
            while self._buffer.size >= self._window:
                self._search_window(self._buffer[:self._window])
                self._buffer = self._buffer[self._hop:].copy()
                self._buffer_start += self._hop
            if (self._last_group_time is not None
                    and self._input_count / self.sample_rate - self._last_group_time > 3.0):
                self._clear_metadata()
        return self.snapshot()
