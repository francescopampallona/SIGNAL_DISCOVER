import unittest

import numpy as np

from signal_discover.text_content import _crc16_x25, decode_ax25


def reference_fcs(data):
    """MSB-first polynomial division with reversed octets, independent encoding."""
    value = 0xffff
    for octet in data:
        reversed_octet = int(f"{octet:08b}"[::-1], 2)
        value ^= reversed_octet << 8
        for _ in range(8):
            value = ((value << 1) ^ (0x1021 if value & 0x8000 else 0)) & 0xffff
    value = int(f"{value:016b}"[::-1], 2) ^ 0xffff
    return value.to_bytes(2, "little")


def address(name, final=False):
    parts = name.split("-")
    ssid = int(parts[1]) if len(parts) == 2 else 0
    return bytes(ord(char) << 1 for char in parts[0].ljust(6)) + bytes([0x60 | ssid << 1 | int(final)])


def frame(payload=b">Prova testo SDR 123", bad_crc=False, pid=0xf0, path=True):
    body = address("APRS") + address("IZ0ABC-7", final=not path)
    if path:
        body += address("WIDE1-1", final=True)
    body += bytes([3, pid]) + payload
    checksum = reference_fcs(body)
    if bad_crc:
        checksum = bytes([checksum[0] ^ 0x80, checksum[1]])
    return body + checksum


def afsk(raw, rate=48000, baud=1200., leading=.0713, tone_offset=0., noise=.0,
         preamble=20, seed=17):
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    bits = []
    ones = 0
    for octet in raw:
        for bit in [(octet >> index) & 1 for index in range(8)]:
            bits.append(bit)
            ones = ones + 1 if bit else 0
            if ones == 5:
                bits.append(0)
                ones = 0
    bits = flag * preamble + bits + flag * 4
    state = 0
    levels = []
    for bit in bits:
        if bit == 0:
            state ^= 1
        levels.append(state)
    count = int(np.ceil(len(levels) * rate / baud))
    index = np.minimum((np.arange(count) * baud / rate).astype(int), len(levels) - 1)
    frequencies = np.where(np.asarray(levels)[index], 1200., 2200.) + tone_offset
    phase = np.cumsum(2 * np.pi * frequencies / rate) + .71
    wave = np.sin(phase)
    rng = np.random.default_rng(seed)
    wave = np.r_[rng.normal(0, noise, int(rate * leading)), wave,
                 rng.normal(0, noise, int(rate * .05))]
    wave += rng.normal(0, noise, len(wave))
    return wave.astype(np.float32)


class TextContentTests(unittest.TestCase):
    def test_crc_matches_standard_check_value(self):
        self.assertEqual(_crc16_x25(b"123456789"), 0x906e)
        self.assertEqual(reference_fcs(b"123456789"), bytes.fromhex("6e90"))

    def test_complete_afsk_frame_with_path_and_text(self):
        result = decode_ax25(afsk(frame()), 48000)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].source, "IZ0ABC-7")
        self.assertEqual(result[0].destination, "APRS")
        self.assertEqual(result[0].text, ">Prova testo SDR 123")
        self.assertTrue(any("FCS" in note for note in result[0].notes))
        self.assertTrue(any("WIDE1-1" in note for note in result[0].notes))

    def test_clock_offset_tone_offset_and_noise(self):
        result = decode_ax25(afsk(frame(b"Messaggio con rumore e clock"), rate=44100,
                                 baud=1203.5, tone_offset=17., noise=.15, leading=.1197), 44100)
        self.assertEqual([item.text for item in result], ["Messaggio con rumore e clock"])

    def test_bit_stuffing_payload_and_repeated_frames_are_deduplicated(self):
        wave = afsk(frame(b"?~~~????~~~~?", path=False))
        result = decode_ax25(np.r_[wave, np.zeros(1200), wave], 48000)
        self.assertEqual([item.text for item in result], ["?~~~????~~~~?"])

    def test_bad_crc_binary_and_unsupported_pid_are_rejected(self):
        for raw in (frame(bad_crc=True), frame(b"binary\x00\xff"), frame(pid=0xcc)):
            with self.subTest(frame=raw):
                self.assertEqual(decode_ax25(afsk(raw), 48000), [])

    def test_truncated_packet_is_rejected(self):
        wave = afsk(frame(b"Frame incompleto"))
        self.assertEqual(decode_ax25(wave[:int(.22 * 48000)], 48000), [])

    def test_noise_tones_and_silence_never_become_text(self):
        rng = np.random.default_rng(9)
        t = np.arange(24000) / 48000
        for wave in (np.zeros(len(t)), rng.normal(size=len(t)), np.sin(2 * np.pi * 1200 * t)):
            self.assertEqual(decode_ax25(wave, 48000), [])

    def test_invalid_input_is_rejected(self):
        for wave, rate in ((np.ones(2000, complex), 48000), (np.ones((2, 1000)), 48000),
                           (np.array([np.nan]), 48000), (np.ones(2000), 1000)):
            with self.assertRaises(ValueError):
                decode_ax25(wave, rate)


if __name__ == "__main__":
    unittest.main()
