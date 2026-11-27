"""RDS protocol and RF-multiplex tests, independent of a connected receiver."""
import json
import unittest

import numpy as np

from signal_discover.rds import RDSDecoder, _groups_from_bits, _text
from signal_discover.streaming_audio import StreamingDemodulator


def _block(data, offset):
    # Serial CRC encoder, separate from the receiver's parallel lookup table.
    crc = 0
    for bit in range(15, -1, -1):
        feedback = ((crc >> 9) & 1) ^ ((data >> bit) & 1)
        crc = (crc << 1) & 1023
        if feedback:
            crc ^= 0x1B9
    word = (data << 10) | (crc ^ offset)
    return [(word >> bit) & 1 for bit in range(25, -1, -1)]


def _bits(groups):
    result = []
    for a, b, c, d in groups:
        offsets = [0xFC, 0x198, 0x350 if b & 0x800 else 0x168, 0x1B4]
        for data, offset in zip((a, b, c, d), offsets):
            result.extend(_block(data, offset))
    return np.asarray(result, dtype=np.uint8)


def _ps(name=b"TEST FM ", pi=0x52A1, version_b=False):
    name = name.ljust(8, b" ")[:8]
    return [(pi, (0x800 if version_b else 0) | index,
             pi if version_b else 0,
             int.from_bytes(name[index * 2:index * 2 + 2], "big"))
            for index in range(4)]


def _rt(text=b"Testo in chiaro", pi=0x52A1, version_b=False, ab=0):
    width = 2 if version_b else 4
    data = text[:31 if version_b else 63] + b"\r"
    data += b" " * ((-len(data)) % width)
    groups = []
    for index in range(len(data) // width):
        part = data[index * width:index * width + width]
        b = 0x2000 | (0x800 if version_b else 0) | (ab << 4) | index
        c = pi if version_b else int.from_bytes(part[:2], "big")
        groups.append((pi, b, c, int.from_bytes(part[-2:], "big")))
    return groups


def _waveform(groups, sample_rate=400000, carrier_offset=0.0, clock_ppm=0.0,
              noise=0.005, prefix=0.0173, seed=5):
    """Independent spectral pulse shaping of differential Manchester chips.

    19 kHz baseband has eight samples/chip. The transmitter's root-raised-
    cosine transfer function (alpha=1) is specified directly in frequency,
    rather than reusing the receiver's time-domain matched-filter formula.
    Includes programme audio, stereo difference, pilot, arbitrary carrier
    phase, leading noise, fractional symbol phase and sample-clock drift.
    """
    bits = _bits(groups)
    differential = np.bitwise_xor.accumulate(bits)
    symbols = 1.0 - 2.0 * differential
    chips = np.empty(bits.size * 2)
    chips[::2] = symbols
    chips[1::2] = -symbols
    impulse = np.zeros(chips.size * 8 + 256)
    impulse[128:128 + chips.size * 8:8] = chips
    frequencies = np.fft.fftfreq(impulse.size, 1 / 19000)
    response = np.where(np.abs(frequencies) < 2375,
                        np.cos(np.pi * frequencies / (2 * 2375)), 0)
    shaped = np.fft.ifft(np.fft.fft(impulse) * response).real * 8
    duration = len(shaped) / 19000
    time = np.arange(int((duration + prefix + 1.2) * sample_rate)) / sample_rate
    source_time = (time - prefix) * (1 + clock_ppm * 1e-6)
    baseband = np.interp(source_time * 19000, np.arange(shaped.size), shaped,
                         left=0, right=0)
    mpx = (0.06 * baseband * np.cos(2 * np.pi * (57000 + carrier_offset) * time + 1.37)
           + 0.1 * np.cos(2 * np.pi * 19000 * time + 0.2)
           + 0.25 * np.sin(2 * np.pi * 1200 * time)
           + 0.12 * np.sin(2 * np.pi * 2200 * time) * np.cos(2 * np.pi * 38000 * time))
    mpx += np.random.default_rng(seed).normal(0, noise, mpx.size)
    return mpx.astype(np.float32)


class RDSProtocolTests(unittest.TestCase):
    def test_crc_offsets_alignment_and_four_complete_blocks(self):
        groups = _ps() + _rt(version_b=True)
        bits = _bits(groups)
        found = _groups_from_bits(np.r_[np.ones(13, dtype=np.uint8), bits])
        self.assertEqual([group for _, group in found], groups)
        self.assertEqual(found[0][0], 13)
        for block_index in range(4):
            damaged = _bits([groups[0]])
            damaged[block_index * 26 + 9] ^= 1
            self.assertEqual(_groups_from_bits(damaged), [])
        self.assertEqual(_groups_from_bits(bits[:103]), [])

    def test_version_b_requires_cprime_and_repeated_pi(self):
        group = _ps(version_b=True)[0]
        good = _bits([group])
        self.assertEqual(len(_groups_from_bits(good)), 1)
        wrong_offset = good.copy()
        wrong_offset[52:78] = _block(group[2], 0x168)
        self.assertEqual(_groups_from_bits(wrong_offset), [])
        wrong_pi = (group[0], group[1], 0x1234, group[3])
        self.assertEqual(_groups_from_bits(_bits([wrong_pi])), [])

    def test_text_requires_two_complete_receptions(self):
        decoder = RDSDecoder()
        for group in _ps():
            decoder._accept_group(group, 0.0)
        self.assertIsNone(decoder.snapshot()["station_name"])
        for group in _ps():
            decoder._accept_group(group, 0.0)
        self.assertEqual(decoder.snapshot()["station_name"], "TEST FM")
        for group in _rt():
            decoder._accept_group(group, 0.0)
        self.assertIsNone(decoder.snapshot()["radio_text"])
        for group in _rt():
            decoder._accept_group(group, 0.0)
        self.assertEqual(decoder.snapshot()["radio_text"], "Testo in chiaro")

    def test_pi_and_radiotext_ab_changes_clear_assembly(self):
        decoder = RDSDecoder()
        for group in (_ps() + _rt()) * 2:
            decoder._accept_group(group, 0.0)
        self.assertEqual(decoder.snapshot()["radio_text"], "Testo in chiaro")
        new_text = _rt(b"Nuovo testo", ab=1)
        decoder._accept_group(new_text[0], 0.0)
        self.assertIsNone(decoder.snapshot()["radio_text"])
        for group in new_text + new_text:
            decoder._accept_group(group, 0.0)
        self.assertEqual(decoder.snapshot()["radio_text"], "Nuovo testo")
        decoder._accept_group(_ps(pi=0x51AB)[0], 0.0)
        snapshot = decoder.snapshot()
        self.assertEqual(snapshot["pi"], "51AB")
        self.assertIsNone(snapshot["station_name"])
        self.assertIsNone(snapshot["radio_text"])

    def test_rt_version_changes_reset_and_dynamic_ps_never_partial(self):
        decoder = RDSDecoder()
        for group in _rt(b"Versione A") * 2:
            decoder._accept_group(group, 0)
        decoder._accept_group(_rt(b"Versione B", version_b=True)[0], 0)
        self.assertIsNone(decoder.snapshot()["radio_text"])
        for group in _rt(b"Versione B", version_b=True) * 2:
            decoder._accept_group(group, 0)
        self.assertEqual(decoder.snapshot()["radio_text"], "Versione B")
        for group in _ps(b"PRIMO   ")[:2] + _ps(b"SECONDO ")[2:]:
            decoder._accept_group(group, 0)
        self.assertIsNone(decoder.snapshot()["station_name"])
        for group in _ps(b"SECONDO ") * 2:
            decoder._accept_group(group, 0)
        self.assertEqual(decoder.snapshot()["station_name"], "SECONDO")

    def test_rds_g0_encoding_is_safe_and_not_latin1(self):
        self.assertEqual(_text(b"Caff\x82 \xa9 5\xab"), "Caffé € 5$")
        self.assertEqual(_text(b"test\rignored"), "test")
        self.assertEqual(_text(b"A\x1bB\x00C"), "A�B C")


class RDSMultiplexTests(unittest.TestCase):
    def test_rf_fm_live_pipeline_recovers_station_and_radiotext(self):
        groups = (_ps() + _rt()) * 4
        multiplex = _waveform(groups, carrier_offset=2.75, clock_ppm=30)
        demodulator = StreamingDemodulator("FM", 200000, -2000000)
        decoder = RDSDecoder(sample_rate=demodulator.mpx_rate)
        input_rate = 8000000
        # Generate continuous FM in bounded 25-ms IQ blocks, including the
        # exact -Fs/4 tuning offset used by the live HackRF input. The only
        # decoder input is the real live demodulator's pre-audio-filter MPX.
        phase = 0.0
        carrier = np.asarray([1, -1j, -1, 1j], dtype=np.complex64)
        received_mpx = 0
        for start in range(0, multiplex.size * 20, 200000):
            count = min(200000, multiplex.size * 20 - start)
            first = start // 20
            segment = multiplex[first:first + (count + 19) // 20 + 1]
            interpolated = np.interp(np.arange(count) / 20.0,
                                     np.arange(segment.size), segment)
            fm_phase = phase + (2 * np.pi * 75000 / input_rate) * np.cumsum(interpolated)
            phase = float(fm_phase[-1] % (2 * np.pi))
            iq = (0.8 * np.exp(1j * fm_phase)
                  * carrier[(start + np.arange(count)) % 4]).astype(np.complex64)
            demodulator.process(iq)
            received_mpx += demodulator.last_mpx.size
            snapshot = decoder.process(demodulator.last_mpx)
        self.assertEqual(received_mpx, multiplex.size)
        self.assertTrue(snapshot["synced"])
        self.assertEqual(snapshot["pi"], "52A1")
        self.assertEqual(snapshot["station_name"], "TEST FM")
        self.assertEqual(snapshot["radio_text"], "Testo in chiaro")
        self.assertGreater(snapshot["groups"], 20)
        self.assertLessEqual(snapshot["groups"], len(groups))

    def test_realistic_mpx_chunked_ps_rt_and_deduplication(self):
        groups = (_ps() + _rt()) * 4
        waveform = _waveform(groups, carrier_offset=7.25, clock_ppm=65, noise=0.035)
        decoder = RDSDecoder()
        # Deliberately unaligned sizes, including one-sample calls.
        cursor = 0
        sizes = (1, 9321, 40000, 19007, 899)
        index = 0
        while cursor < len(waveform):
            chunk_size = sizes[index % len(sizes)]
            snapshot = decoder.process(waveform[cursor:cursor + chunk_size])
            cursor += chunk_size
            index += 1
        self.assertEqual(snapshot["pi"], "52A1")
        self.assertEqual(snapshot["station_name"], "TEST FM")
        self.assertEqual(snapshot["radio_text"], "Testo in chiaro")
        self.assertTrue(snapshot["synced"])
        self.assertGreater(snapshot["groups"], 20)
        self.assertLessEqual(snapshot["groups"], len(groups))
        self.assertEqual(snapshot["valid_blocks"], snapshot["groups"] * 4)
        json.dumps(snapshot)  # No NumPy scalars leak into the public API.
        self.assertLess(decoder._buffer.size, decoder._window)

    def test_192k_version_b_and_no_pilot_requirement(self):
        rate = 192000
        groups = (_ps(version_b=True) + _rt(b"Versione B", version_b=True)) * 3
        waveform = _waveform(groups, sample_rate=rate, carrier_offset=-13, clock_ppm=-80)
        time = np.arange(len(waveform)) / rate
        waveform -= (0.1 * np.cos(2 * np.pi * 19000 * time + 0.2)).astype(np.float32)
        decoder = RDSDecoder(rate)
        snapshot = decoder.process(waveform)
        self.assertEqual(snapshot["station_name"], "TEST FM")
        self.assertEqual(snapshot["radio_text"], "Versione B")

    def test_noise_silence_audio_and_carrier_do_not_create_metadata(self):
        rate = 192000
        time = np.arange(3 * rate) / rate
        noise = np.random.default_rng(8).normal(0, 0.25, len(time))
        for source in (np.zeros(rate * 2), noise,
                       noise + .2 * np.cos(2 * np.pi * 57001.9 * time)
                       + .4 * np.sin(2 * np.pi * 2300 * time)):
            snapshot = RDSDecoder(rate).process(source)
            self.assertEqual(snapshot["groups"], 0)
            self.assertFalse(snapshot["synced"])
            self.assertIsNone(snapshot["station_name"])

    def test_missing_groups_and_loss_of_sync_clear_visible_text(self):
        decoder = RDSDecoder(192000)
        source = _waveform(_ps() * 5, sample_rate=192000)
        self.assertEqual(decoder.process(source)["station_name"], "TEST FM")
        previous_groups = decoder.snapshot()["groups"]
        snapshot = decoder.process(np.zeros(192000 * 4, dtype=np.float32))
        self.assertFalse(snapshot["synced"])
        self.assertIsNone(snapshot["pi"])
        self.assertIsNone(snapshot["station_name"])
        self.assertEqual(snapshot["groups"], previous_groups)
        decoder.reset()
        self.assertEqual(decoder.snapshot()["groups"], 0)
        self.assertIsNone(decoder.snapshot()["pi"])

    def test_truncated_groups_never_create_text(self):
        bits = _bits(_ps())
        for length in (0, 1, 25, 26, 52, 78, 103):
            self.assertEqual(_groups_from_bits(bits[:length]), [])
        # A single valid PS cycle is not enough even though many timing
        # hypotheses see the same physical transmission in overlapping windows.
        waveform = _waveform(_ps(), sample_rate=192000)
        snapshot = RDSDecoder(192000).process(waveform)
        self.assertIsNone(snapshot["station_name"])
        self.assertLessEqual(snapshot["groups"], 4)

    def test_invalid_inputs_and_nonfinite_reset(self):
        for rate in (48000, 96000, 400000.0, -1):
            with self.assertRaises(ValueError):
                RDSDecoder(rate)
        decoder = RDSDecoder()
        for source in (np.ones((2, 3)), np.ones(3, dtype=complex), np.array([np.nan])):
            with self.assertRaises(ValueError):
                decoder.process(source)
        self.assertEqual(decoder.process(np.empty(0))["groups"], 0)


if __name__ == "__main__":
    unittest.main()
