import unittest

import numpy as np

from signal_discover.fm_stereo import FMStereoDecoder
from signal_discover.streaming_audio import StreamingDemodulator


RATE = 400_000


def multiplex(duration=1., pilot=.09, detuning=0., phase=0.):
    t = np.arange(round(duration * RATE), dtype=np.float64) / RATE
    left = .30 * np.sin(2 * np.pi * 1000 * t)
    right = .25 * np.sin(2 * np.pi * 2500 * t)
    theta = 2 * np.pi * (19_000 + detuning) * t + phase
    # ITU BS.450: positive zero crossings of S coincide with pilot zeros.
    return ((left + right) / 2 + (left - right) / 2 * np.sin(2 * theta)
            + pilot * np.sin(theta)).astype(np.float32)


def tone_level(audio, frequency, rate=RATE):
    positions = np.arange(len(audio), dtype=np.float64)
    return abs(np.sum(audio * np.exp(-2j * np.pi * frequency * positions / rate))) * 2 / len(audio)


class FMStereoTests(unittest.TestCase):
    def test_independent_left_right_tones_have_low_crosstalk(self):
        decoder = FMStereoDecoder()
        output = decoder.process(multiplex())
        self.assertEqual(output.shape, (RATE, 2))
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(decoder.metadata["stereo_locked"])
        self.assertGreater(decoder.metadata["stereo_blend"], .99)
        settled = output[RATE // 2:]
        for channel, wanted, leakage in ((0, 1000, 2500), (1, 2500, 1000)):
            desired = tone_level(settled[:, channel], wanted)
            other = tone_level(settled[:, channel], leakage)
            self.assertGreater(20 * np.log10(desired / max(other, 1e-12)), 45.)
        # Equal deemphasis in both channels, matching Europe's 50 us curve.
        measured = tone_level(settled[:, 0], 1000) / tone_level(settled[:, 1], 2500)
        expected = .30 / .25 * np.sqrt((1 + (2 * np.pi * 2500 * 50e-6) ** 2)
                                     / (1 + (2 * np.pi * 1000 * 50e-6) ** 2))
        self.assertAlmostEqual(measured, expected, delta=.015)

    def test_pilot_phase_and_frequency_errors_recover_correct_channel_orientation(self):
        for detuning, phase in ((-12., -2.2), (2., .8), (12., 2.7)):
            with self.subTest(detuning=detuning, phase=phase):
                decoder = FMStereoDecoder()
                output = decoder.process(multiplex(detuning=detuning, phase=phase))[RATE // 2:]
                self.assertTrue(decoder.metadata["stereo_locked"])
                self.assertAlmostEqual(decoder.metadata["pilot_frequency_hz"], 19_000 + detuning, delta=.2)
                self.assertGreater(tone_level(output[:, 0], 1000), 50 * tone_level(output[:, 1], 1000))
                self.assertGreater(tone_level(output[:, 1], 2500), 50 * tone_level(output[:, 0], 2500))

    def test_arbitrary_chunk_boundaries_preserve_every_output_sample(self):
        mpx = multiplex(duration=.6, detuning=1.3, phase=1.7)
        expected = FMStereoDecoder().process(mpx)
        decoder = FMStereoDecoder()
        parts = []
        offsets = (0, 1, 397, 19201, 40005, 182765, len(mpx))
        for left, right in zip(offsets, offsets[1:]):
            parts.append(decoder.process(mpx[left:right]))
        actual = np.concatenate(parts)
        np.testing.assert_array_equal(actual, expected)
        self.assertLess(len(decoder.pending), decoder.block_size)

    def test_missing_or_weak_pilot_and_noise_do_not_claim_stereo(self):
        rng = np.random.default_rng(115)
        for mpx in (multiplex(pilot=0.), multiplex(pilot=.003),
                    rng.normal(0, .25, RATE).astype(np.float32)):
            with self.subTest(pilot_amplitude=float(np.std(mpx))):
                decoder = FMStereoDecoder()
                output = decoder.process(mpx)
                self.assertFalse(decoder.metadata["stereo_locked"])
                self.assertLess(decoder.metadata["stereo_blend"], .001)
                np.testing.assert_array_equal(output[:, 0], output[:, 1])

    def test_lost_pilot_fades_to_mono_without_resetting_audio(self):
        decoder = FMStereoDecoder()
        decoder.process(multiplex(duration=.5))
        self.assertTrue(decoder.metadata["stereo_locked"])
        before = decoder.metadata["stereo_blend"]
        first = decoder.process(multiplex(duration=.05, pilot=0.))
        self.assertGreater(decoder.metadata["stereo_blend"], 0.)
        last = decoder.process(multiplex(duration=.45, pilot=0.))
        self.assertFalse(decoder.metadata["stereo_locked"])
        self.assertLess(decoder.metadata["stereo_blend"], .001)
        self.assertGreater(before, decoder.metadata["stereo_blend"])
        self.assertLess(np.max(abs(last[-20_000:, 0] - last[-20_000:, 1])), .001)
        self.assertTrue(np.isfinite(first).all() and np.isfinite(last).all())

    def test_full_rf_pipeline_exposes_raw_mpx_and_two_distinct_output_channels(self):
        count = 8_000_000
        fs = 8_000_000
        decoder = StreamingDemodulator("FM", 200_000., -2_000_000.)
        parts, previous_phase = [], 0.
        for start in range(0, count, 200_000):
            t = np.arange(start, start + 200_000, dtype=np.float64) / fs
            theta = 2 * np.pi * 19_000 * t + .3
            left = .3 * np.sin(2 * np.pi * 1000 * t)
            right = .25 * np.sin(2 * np.pi * 2500 * t)
            mpx = (left + right) / 2 + (left - right) / 2 * np.sin(2 * theta) + .09 * np.sin(theta)
            phase = previous_phase + np.cumsum(mpx * (2 * np.pi * 75_000 / fs))
            previous_phase = phase[-1]
            iq = (.45 * np.exp(1j * phase)).astype(np.complex64)
            for index, carrier in enumerate((1, -1j, -1, 1j)):
                iq[index::4] *= carrier
            parts.append(decoder.process(iq))
        audio = np.concatenate(parts)
        self.assertEqual((decoder.channels, decoder.mpx_rate), (2, RATE))
        self.assertEqual(decoder.last_mpx.shape, (10_000,))
        self.assertEqual(audio.shape, (48_000, 2))
        self.assertTrue(decoder.metadata["stereo_locked"])
        settled = audio[24_000:]
        self.assertGreater(tone_level(settled[:, 0], 1000, 48000),
                           25 * tone_level(settled[:, 1], 1000, 48000))
        self.assertGreater(tone_level(settled[:, 1], 2500, 48000),
                           25 * tone_level(settled[:, 0], 2500, 48000))
        narrow = StreamingDemodulator("FM", 20_000., -2_000_000.)
        narrow.process(iq[:200_000])
        self.assertEqual(narrow.channels, 1)
        self.assertEqual(len(narrow.last_mpx), 0)


if __name__ == "__main__":
    unittest.main()
