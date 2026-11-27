import unittest

import numpy as np

from signal_discover.models import Capture
from signal_discover.video_content import decode_analog_video


def composite_video(rate, duration=.12, standard="PAL", vertical=True):
    """Generate composite sync/blanking/luminance, independently of decoder."""
    line = 64e-6 if standard == "PAL" else 1001 / 15_750_000
    field = .020 if standard == "PAL" else 1001 / 60000
    eq_count = 5 if standard == "PAL" else 6
    t = np.arange(int(rate * duration)) / rate
    field_number = np.floor(t / field).astype(int)
    field_t = t - field_number * field
    line_t = np.mod(field_t, line)
    # Wide alternating bars move across the active image in consecutive fields.
    x = np.clip((line_t - 10.5e-6) / 51.5e-6, 0, 1)
    luminance = .12 + .58 * (((x * 4 + field_number * .3) % 2) > 1)
    video = np.where((line_t >= 10.5e-6) & (line_t < line - 1.5e-6), luminance, 0.)
    video[line_t < 4.7e-6] = -.3
    if vertical:
        halfline = line / 2
        slot = np.floor(field_t / halfline).astype(int)
        phase = np.mod(field_t, halfline)
        prepost = ((slot < eq_count) | ((slot >= 2 * eq_count) & (slot < 3 * eq_count)))
        video[prepost] = 0
        video[prepost & (phase < 2.35e-6)] = -.3
        broad = (slot >= eq_count) & (slot < 2 * eq_count)
        video[broad] = 0
        video[broad & (phase < halfline - 4.7e-6)] = -.3
        blank = (field_t < 24 * line) & (slot >= 3 * eq_count)
        video[blank] = 0
        video[blank & (line_t < 4.7e-6)] = -.3
    return video.astype(np.float32)


def rf_capture(video, rate, family="AM", offset=1_000_000, noise=.001):
    t = np.arange(video.size) / rate
    if family == "AM":
        # Negative television modulation: largest carrier at sync tips.
        wave = .48 - .30 * video
    else:
        wave = .45 * np.exp(2j * np.pi * np.cumsum(video.astype(np.float64) * 450_000) / rate)
    iq = wave * np.exp(2j * np.pi * offset * t)
    rng = np.random.default_rng(22)
    iq += noise * (rng.normal(size=iq.size) + 1j * rng.normal(size=iq.size))
    return Capture(iq.astype(np.complex64), rate, 100e6 - offset, 100e6, demo=True)


class VideoContentTests(unittest.TestCase):
    RATE = 4_000_000

    def test_pal_am_reconstructs_moving_grayscale_fields(self):
        cap = rf_capture(composite_video(self.RATE), self.RATE)
        result = decode_analog_video(cap, "AM", 2_000_000)
        self.assertIsNotNone(result)
        self.assertIn("625/50", result.standard)
        self.assertAlmostEqual(result.frame_rate, 50, delta=.1)
        self.assertGreaterEqual(len(result.frames), 3)
        self.assertEqual(result.frames[0].shape, (288, 320))
        self.assertEqual(result.frames[0].dtype, np.uint8)
        self.assertGreater(np.std(result.frames[0]), 40)
        self.assertGreater(np.mean(abs(result.frames[0].astype(float) - result.frames[1])), 15)
        self.assertGreaterEqual(result.evidence["vertical_groups"], 3)

    def test_ntsc_fm_reconstructs_fields_and_keeps_field_rate(self):
        cap = rf_capture(composite_video(self.RATE, standard="NTSC"), self.RATE, "FM")
        result = decode_analog_video(cap, "FM", 2_000_000)
        self.assertIsNotNone(result)
        self.assertIn("525/59.94", result.standard)
        self.assertAlmostEqual(result.frame_rate, 60000 / 1001, delta=.15)
        self.assertEqual(result.frames[0].shape, (240, 320))
        self.assertTrue(any("campo" in note for note in result.notes))

    def test_horizontal_sync_without_vertical_sync_is_not_video(self):
        cap = rf_capture(composite_video(self.RATE, vertical=False), self.RATE)
        self.assertIsNone(decode_analog_video(cap, "AM", 2_000_000))

    def test_wrong_vertical_cadence_is_not_accepted(self):
        first_ten_ms = composite_video(self.RATE)[:int(self.RATE * .010)]
        cap = rf_capture(np.tile(first_ten_ms, 12), self.RATE)
        self.assertIsNone(decode_analog_video(cap, "AM", 2_000_000))

    def test_inverted_fm_polarity_and_clipped_input(self):
        video = -composite_video(self.RATE)
        result = decode_analog_video(rf_capture(video, self.RATE, "FM"), "FM", 2_000_000)
        self.assertIsNotNone(result)
        self.assertEqual(result.evidence["sync_polarity"], -1)
        cap = Capture(np.full(400_000, .992 + 0j, dtype=np.complex64), self.RATE, 100e6, 100e6)
        self.assertIsNone(decode_analog_video(cap, "AM", 2_000_000))

    def test_audio_line_frequency_tone_and_noise_do_not_become_video(self):
        t = np.arange(int(self.RATE * .1)) / self.RATE
        for signal in (.3 * np.sin(2 * np.pi * 15625 * t), np.random.default_rng(5).normal(0, .1, len(t))):
            with self.subTest(noise=np.std(signal)):
                self.assertIsNone(decode_analog_video(rf_capture(signal, self.RATE), "AM", 2_000_000))

    def test_narrow_or_unsupported_signal_is_not_video(self):
        cap = rf_capture(composite_video(self.RATE), self.RATE)
        self.assertIsNone(decode_analog_video(cap, "AM", 50_000))
        self.assertIsNone(decode_analog_video(cap, "PSK", 2_000_000))

    def test_bad_samples_and_outside_capture_raise_clear_errors(self):
        cap = rf_capture(composite_video(self.RATE), self.RATE)
        cap.samples[500] = np.nan + 0j
        with self.assertRaisesRegex(ValueError, "non finiti"):
            decode_analog_video(cap, "AM", 2_000_000)
        cap = Capture(np.ones(100_000, dtype=np.complex64), self.RATE, 100e6, 110e6)
        with self.assertRaisesRegex(ValueError, "fuori"):
            decode_analog_video(cap, "AM", 2_000_000)

    def test_preview_is_bounded_and_short_capture_is_rejected(self):
        cap = rf_capture(composite_video(self.RATE, duration=.4), self.RATE)
        result = decode_analog_video(cap, "AM", 2_000_000)
        self.assertIsNotNone(result)
        self.assertLessEqual(len(result.frames), 12)
        self.assertLessEqual(result.evidence["processed_duration_s"], .32)
        cap.samples = cap.samples[:int(self.RATE * .02)]
        self.assertIsNone(decode_analog_video(cap, "AM", 2_000_000))


if __name__ == "__main__":
    unittest.main()
