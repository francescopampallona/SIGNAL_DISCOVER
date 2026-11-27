"""Conservative AX.25 UI text decoder for Bell 202 AFSK audio.

Only complete HDLC frames with a valid CRC-16/X.25 FCS, legal AX.25
addresses, UI control and PID 0xF0 are returned. Readable tone patterns alone
are never reported as text. There is no interpretation of arbitrary digital
modulations, encryption or higher-layer protocols.

Protocol reference: https://files.tapr.org/tech_docs/AX25/AX25.2.2.pdf
Bell 202 modem parameters: https://github.com/wb2osz/direwolf/blob/dev/doc/User-Guide.pdf
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import List, Optional, Tuple

import numpy as np
from scipy import signal


@dataclass
class TextMessage:
    protocol: str
    source: str
    destination: str
    text: str
    notes: List[str] = field(default_factory=list)


_FLAG = bytes((0, 1, 1, 1, 1, 1, 1, 0))
_MODEM_RATE = 12_000


def _crc16_x25(data: bytes) -> int:
    """Reflected 0x1021 polynomial, initial/final XOR 0xffff."""
    value = 0xFFFF
    for octet in data:
        value ^= octet
        for _ in range(8):
            value = (value >> 1) ^ (0x8408 if value & 1 else 0)
    return value ^ 0xFFFF


def _unstuff(segment: bytes) -> Optional[bytes]:
    output = []
    consecutive = 0
    for bit in segment:
        if consecutive == 5:
            if bit:
                return None  # Abort/invalid run, not a stuffed zero.
            consecutive = 0
            continue
        output.append(bit)
        consecutive = consecutive + 1 if bit else 0
    if len(output) % 8 or not output or consecutive == 5:
        return None
    return np.packbits(np.asarray(output, dtype=np.uint8), bitorder="little").tobytes()


def _parse_ui(frame: bytes) -> Optional[TextMessage]:
    if len(frame) < 19 or len(frame) > 330:
        return None
    if _crc16_x25(frame[:-2]) != int.from_bytes(frame[-2:], "little"):
        return None
    body = frame[:-2]
    addresses = []
    offset = 0
    terminated = False
    while offset + 7 <= len(body) and len(addresses) < 10:
        block = body[offset:offset + 7]
        if any(value & 1 for value in block[:6]) or block[6] & 0x60 != 0x60:
            return None
        address = "".join(chr(value >> 1) for value in block[:6])
        callsign = address.rstrip(" ")
        if not callsign or any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" for char in callsign):
            return None
        ssid = (block[6] >> 1) & 15
        addresses.append(callsign + (f"-{ssid}" if ssid else ""))
        offset += 7
        if block[6] & 1:
            terminated = True
            break
    if not terminated or len(addresses) < 2 or offset + 2 >= len(body):
        return None
    if body[offset] not in (0x03, 0x13) or body[offset + 1] != 0xF0:
        return None
    payload = body[offset + 2:]
    if not 1 <= len(payload) <= 256:
        return None
    if any(value not in (9, 10, 13) and not 32 <= value <= 126 for value in payload):
        return None
    text = payload.decode("ascii").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    if not text.strip():
        return None
    notes = ["Frame AX.25 UI, PID 0xF0; FCS CRC-16/X.25 verificato.",
             "AFSK 1200 baud, toni 1200/2200 Hz; testo ASCII del pacchetto."]
    if len(addresses) > 2:
        notes.append("Percorso: " + ", ".join(addresses[2:]))
    return TextMessage("AX.25 / AFSK1200", addresses[1], addresses[0], text, notes)


def _frames(bits: np.ndarray):
    """Yield decoded frames and their bit positions, bounded by HDLC flags."""
    stream = bits.astype(np.uint8, copy=False).tobytes()
    previous = stream.find(_FLAG)
    if previous < 0:
        return
    while True:
        current = stream.find(_FLAG, previous + 1)
        if current < 0:
            return
        length = current - previous - 8
        if 19 * 8 <= length <= 330 * 8 * 6 // 5:
            frame = _unstuff(stream[previous + 8:current])
            if frame is not None:
                message = _parse_ui(frame)
                if message is not None:
                    yield previous, frame, message
        previous = current


def decode_ax25(audio: np.ndarray, sample_rate: int) -> List[TextMessage]:
    """Decode bounded real audio, returning only validated readable UI frames.

    Uses noncoherent energy discrimination, NRZI and an oversampled timing
    search over approximately +/-1% symbol-clock error. This small preview
    decoder is deliberately stricter and less sensitive than a full TNC.
    No text is returned for incomplete, corrupted, binary or unsupported frames.
    Input is limited to 30 seconds; normal content previews use two seconds.
    """
    samples = np.asarray(audio)
    if samples.ndim != 1 or np.iscomplexobj(samples) or not np.issubdtype(samples.dtype, np.number):
        raise ValueError("Il decoder AX.25 richiede un vettore audio mono reale.")
    if not np.isfinite(sample_rate) or int(sample_rate) != sample_rate or not 8_000 <= sample_rate <= 384_000:
        raise ValueError("Sample rate audio AX.25 non valido (8000–384000 Hz).")
    sample_rate = int(sample_rate)
    if samples.size > sample_rate * 30:
        raise ValueError("Il decoder di anteprima AX.25 accetta al massimo 30 secondi.")
    if not np.isfinite(samples).all():
        raise ValueError("L’audio AX.25 contiene valori non finiti.")
    if samples.size < sample_rate * .12:
        return []
    work = samples.astype(np.float64, copy=False)
    work = work - np.mean(work)
    peak = float(np.max(abs(work)))
    if peak < 1e-12:
        return []
    work = work / peak
    common = gcd(sample_rate, _MODEM_RATE)
    work = signal.resample_poly(work, _MODEM_RATE // common, sample_rate // common)
    # A broad audio prefilter suppresses DC/voice rumble without narrowing the
    # approximately one-symbol transition bandwidth of Bell 202.
    work = signal.sosfiltfilt(signal.butter(4, [600, 2900], btype="bandpass",
                                         fs=_MODEM_RATE, output="sos"), work)
    length = 10  # One nominal symbol at the internal sample rate.
    indices = np.arange(length)
    energies = []
    for tone in (1200., 2200.):
        kernel = np.exp(2j * np.pi * tone * indices / _MODEM_RATE)
        correlation = signal.convolve(work, kernel, mode="same", method="direct")
        energies.append(abs(correlation) ** 2)
    discriminator = energies[0] - energies[1]
    decoded = {}
    # Try nominal timing first, then progressively larger clock deviations.
    errors = sorted(np.arange(-12., 12.01, .5), key=abs)
    for error in errors:
        step = _MODEM_RATE / (1200. + error)
        for fraction in np.arange(16) / 16:
            positions = np.arange(fraction * step, len(discriminator) - 1, step)
            sampled = discriminator[np.rint(positions).astype(np.int64)] >= 0
            # NRZI zero changes tone, one keeps it. Absolute tone polarity is
            # immaterial, so an additional inversion hypothesis is unnecessary.
            bits = sampled[1:] == sampled[:-1]
            for position, raw, message in _frames(bits):
                start = float(positions[min(position + 1, positions.size - 1)])
                if raw not in decoded or start < decoded[raw][0]:
                    decoded[raw] = (start, message)
    return [message for _, message in sorted(decoded.values(), key=lambda item: item[0])]
