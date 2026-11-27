import unittest

import numpy as np
from scipy import signal

from signal_discover.live_audio import _demo_iq
from signal_discover.streaming_audio import AudioRingBuffer, StreamingDemodulator, StreamingResampler


class StreamingDSPTests(unittest.TestCase):
    def test_polyphase_clock_and_history_match_one_continuous_convolution(self):
        rng = np.random.default_rng(234)
        for up, down in ((1, 20), (3, 25)):
            with self.subTest(up=up, down=down):
                source = rng.normal(size=4311).astype(np.float32)
                taps = signal.firwin(101, .05).astype(np.float32) * up
                dsp = StreamingResampler(taps, up, down)
                position, parts = 0, []
                while position < len(source):
                    size = int(rng.integers(1, 192))
                    parts.append(dsp.process(source[position:position + size]))
                    position += size
                actual = np.concatenate(parts)
                expected = signal.upfirdn(taps, source, up, down)[:(len(source) * up + down - 1) // down]
                np.testing.assert_allclose(actual, expected, atol=2e-7)

    def test_am_fm_boundaries_match_uninterrupted_processing(self):
        for family, bandwidth in (("AM", 12_000), ("FM", 20_000), ("FM", 200_000)):
            with self.subTest(family=family, bandwidth=bandwidth):
                source = _demo_iq(0, 800_000, family, bandwidth >= 75_000, -2_000_000)
                whole = StreamingDemodulator(family, bandwidth, -2_000_000).process(source)
                dsp = StreamingDemodulator(family, bandwidth, -2_000_000)
                boundaries = [0, 17, 210017, 430159, 700000, len(source)]
                chunks = [dsp.process(source[left:right]) for left, right in zip(boundaries, boundaries[1:])]
                streamed = np.concatenate(chunks)
                self.assertEqual(len(streamed), 4800)
                np.testing.assert_allclose(streamed, whole, atol=1e-5)
                self.assertEqual(streamed.dtype, np.float32)
                self.assertLessEqual(np.max(abs(streamed)), .5)
                audible = streamed[:, 0] if streamed.ndim == 2 else streamed
                frequencies, power = signal.periodogram(audible[1000:], 48000)
                self.assertAlmostEqual(frequencies[np.argmax(power)], 1000, delta=15)

    def test_both_offset_directions_recover_same_tone(self):
        results = []
        for offset in (-2_000_000, 2_000_000):
            source = _demo_iq(0, 400_000, "FM", True, offset)
            results.append(StreamingDemodulator("FM", 200_000, offset).process(source))
        np.testing.assert_allclose(results[0], results[1], atol=1e-6)

    def test_invalid_inputs_are_rejected_and_empty_blocks_do_not_advance_state(self):
        with self.assertRaises(ValueError):
            StreamingDemodulator("PSK", 20_000, -2_000_000)
        with self.assertRaises(ValueError):
            StreamingDemodulator("FM", 20_000, 0)
        dsp = StreamingDemodulator("AM", 20_000, -2_000_000)
        self.assertEqual(len(dsp.process(np.empty(0, np.complex64))), 0)
        with self.assertRaises(ValueError):
            dsp.process(np.array([np.nan + 0j]))


class AudioBufferTests(unittest.TestCase):
    def render(self, ring, count):
        out = np.ones((count, 1), np.float32)
        ring.callback(out, count, None, None)
        return out[:, 0]

    def test_fifo_wrap_and_volume_changes_preserve_sample_order(self):
        ring = AudioRingBuffer(8)
        ring.volume = .5
        ring.write(np.arange(6, dtype=np.float32))
        np.testing.assert_array_equal(self.render(ring, 4), np.arange(4) * .5)
        ring.write(np.arange(6, 11, dtype=np.float32))
        ring.volume = .25
        np.testing.assert_array_equal(self.render(ring, 7), np.arange(4, 11) * .25)
        self.assertEqual((ring.underruns, ring.dropped_frames), (0, 0))

    def test_overflow_discards_oldest_frames_and_reports_exact_count(self):
        ring = AudioRingBuffer(5)
        ring.volume = 1.
        ring.write(np.arange(4, dtype=np.float32))
        ring.write(np.arange(4, 8, dtype=np.float32))
        np.testing.assert_array_equal(self.render(ring, 5), np.arange(3, 8))
        self.assertEqual(ring.dropped_frames, 3)
        ring.write(np.arange(10, dtype=np.float32))
        self.assertEqual(ring.dropped_frames, 8)
        np.testing.assert_array_equal(self.render(ring, 5), np.arange(5, 10))

    def test_underflow_and_lock_contention_return_silence_without_blocking(self):
        ring = AudioRingBuffer(8)
        ring.write(np.array([.4, .8], np.float32))
        np.testing.assert_allclose(self.render(ring, 4), [.1, .2, 0., 0.])
        self.assertEqual(ring.underruns, 1)
        with ring.lock:
            np.testing.assert_array_equal(self.render(ring, 4), np.zeros(4))
        self.assertEqual(ring.underruns, 2)

    def test_stereo_ring_keeps_channels_distinct_and_counts_frames(self):
        ring = AudioRingBuffer(5, channels=2)
        ring.volume = .5
        samples = np.column_stack((np.arange(8), -np.arange(8))).astype(np.float32)
        ring.write(samples[:4])
        out = np.empty((3, 2), np.float32)
        ring.callback(out, 3, None, None)
        np.testing.assert_array_equal(out, samples[:3] * .5)
        ring.write(samples[4:])
        out = np.empty((5, 2), np.float32)
        ring.callback(out, 5, None, None)
        np.testing.assert_array_equal(out, samples[3:] * .5)
        self.assertEqual((ring.played_frames, ring.available, ring.dropped_frames), (8, 0, 0))
        with self.assertRaises(ValueError):
            ring.write(np.ones(4, np.float32))


if __name__ == "__main__":
    unittest.main()
