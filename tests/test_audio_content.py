import tempfile
from pathlib import Path
import unittest
import wave

import numpy as np
from scipy import signal

from signal_discover.audio_content import AudioPreview, demodulate_audio, fm_baseband, write_wav
from signal_discover.models import Capture


class AudioContentTests(unittest.TestCase):
    def make_capture(self, family="FM", rate=1_000_000, duration=.2, tone=1000, offset=-200_000):
        t = np.arange(int(rate * duration)) / rate
        if family == "AM":
            envelope = .35 * (1 + .5 * np.sin(2 * np.pi * tone * t))
            samples = envelope.astype(np.complex64)
        else:
            samples = .4 * np.exp(1j * 2 * np.pi * np.cumsum(20_000 * np.sin(2 * np.pi * tone * t)) / rate)
        samples = samples * np.exp(2j * np.pi * offset * t)
        return Capture(samples.astype(np.complex64), rate, 100e6 - offset, 100e6)

    def dominant(self, preview):
        f, p = signal.welch(preview.samples, fs=preview.sample_rate, nperseg=min(4096, len(preview.samples)))
        return float(f[np.argmax(p)])

    def test_am_tone_recovers_after_offset_tuning(self):
        preview = demodulate_audio(self.make_capture("AM"), "AM", 20_000)
        self.assertIsNotNone(preview)
        self.assertAlmostEqual(self.dominant(preview), 1000, delta=20)
        self.assertEqual(preview.sample_rate, 48000)
        self.assertEqual(preview.samples.dtype, np.float32)
        self.assertLessEqual(float(np.max(abs(preview.samples))), .50001)
        self.assertIn("possibile", preview.mode)

    def test_wide_fm_tone_and_raw_discriminator(self):
        capture = self.make_capture(tone=2200)
        preview = demodulate_audio(capture, "FM", 150_000)
        self.assertIsNotNone(preview)
        self.assertAlmostEqual(self.dominant(preview), 2200, delta=20)
        raw, rate = fm_baseband(capture, 150_000)
        self.assertEqual(rate, 48000)
        self.assertGreater(float(np.std(raw)), 10000)
        self.assertIn("50 µs", " ".join(preview.notes))

    def test_verified_stereo_pilot_allows_fading_broadcast_preview(self):
        rate = 1_000_000
        t = np.arange(250_000) / rate
        mpx = 25_000 * np.sin(2 * np.pi * 1000 * t) + 6750 * np.sin(2 * np.pi * 19000 * t)
        envelope = .25 * (1 + .8 * np.sin(2 * np.pi * 31 * t))
        samples = envelope * np.exp(2j * np.pi * (np.cumsum(mpx) / rate - 200_000 * t))
        capture = Capture(samples.astype(np.complex64), rate, 100.2e6, 100e6)
        preview = demodulate_audio(capture, "FM", 200_000)
        self.assertIsNotNone(preview)
        self.assertGreater(preview.evidence["envelope_cv"], .48)
        self.assertEqual(preview.evidence["fm_pilot_detected"], 1.)
        self.assertAlmostEqual(self.dominant(preview), 1000, delta=20)
        self.assertIn("Pilota stereo", " ".join(preview.notes))

    def test_raw_fm_preserves_afsk_tones(self):
        capture = self.make_capture(tone=2200)
        raw, rate = fm_baseband(capture, 100_000, output_rate=22050)
        f, p = signal.welch(raw, fs=rate, nperseg=2048)
        self.assertAlmostEqual(float(f[np.argmax(p)]), 2200, delta=20)

    def test_strong_adjacent_carrier_is_rejected(self):
        capture = self.make_capture("AM", tone=1200)
        t = np.arange(len(capture.samples)) / capture.sample_rate
        # Strong neighbour lies 100 kHz from the wanted channel, with a
        # competing 3-kHz audio tone. Keep ADC components below clipping.
        neighbour = .3 * (1 + .4 * np.sin(2 * np.pi * 3000 * t)) * np.exp(2j * np.pi * (-100_000) * t)
        capture.samples += neighbour.astype(np.complex64)
        preview = demodulate_audio(capture, "AM", 20_000)
        self.assertIsNotNone(preview)
        self.assertAlmostEqual(self.dominant(preview), 1200, delta=20)

    def test_noise_silence_and_carrier_do_not_become_audio(self):
        rng = np.random.default_rng(414)
        rate, count = 1_000_000, 200_000
        t = np.arange(count) / rate
        samples = (rng.normal(0, .03, count) + 1j * rng.normal(0, .03, count)).astype(np.complex64)
        for family in ("AM", "FM"):
            for data in (samples, np.zeros(count, dtype=np.complex64),
                         (.4 * np.exp(-2j * np.pi * 200_000 * t)).astype(np.complex64)):
                with self.subTest(family=family, std=float(np.std(abs(data)))):
                    self.assertIsNone(demodulate_audio(Capture(data, rate, 100.2e6, 100e6), family, 100_000))

    def test_unsupported_family_never_claims_audio(self):
        self.assertIsNone(demodulate_audio(self.make_capture(), "PSK", 100_000))

    def test_heavily_clipped_input_has_no_normalized_preview(self):
        capture = self.make_capture()
        capture.samples *= 4
        self.assertIsNone(demodulate_audio(capture, "FM", 150_000))

    def test_invalid_iq_is_rejected(self):
        capture = self.make_capture()
        capture.samples[100] = np.nan + 1j
        with self.assertRaisesRegex(ValueError, "non finiti"):
            fm_baseband(capture)
        capture = self.make_capture()
        capture.requested_hz = capture.center_hz + capture.sample_rate
        with self.assertRaisesRegex(ValueError, "banda utile"):
            fm_baseband(capture)

    def test_wav_has_mono_pcm_header_and_bounded_volume(self):
        preview = AudioPreview(np.array([-2., -.5, 0., .5, 2.], np.float32), 48000, "test", "bassa", [], {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.wav"
            write_wav(path, preview, volume=.25)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1, 2, 48000))
                values = np.frombuffer(audio.readframes(20), dtype="<i2")
            self.assertLessEqual(int(max(abs(values))), 8192)
            with self.assertRaises(ValueError):
                write_wav(path, preview, volume=float("nan"))

    def test_chunk_boundary_preserves_fm_tone(self):
        capture = self.make_capture(rate=8_000_000, duration=.1, tone=1700, offset=-2_000_000)
        preview = demodulate_audio(capture, "FM", 150_000)
        self.assertIsNotNone(preview)
        self.assertAlmostEqual(self.dominant(preview), 1700, delta=20)
        self.assertGreater(len(preview.samples), 3500)


if __name__ == "__main__":
    unittest.main()
