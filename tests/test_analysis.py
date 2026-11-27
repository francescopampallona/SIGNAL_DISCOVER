import unittest

import numpy as np

from signal_discover.analysis import analyze
from signal_discover.models import Capture


class AnalysisTests(unittest.TestCase):
    RATE = 1_000_000

    def setUp(self):
        self.rng = np.random.default_rng(1729)
        self.t = np.arange(100_000) / self.RATE

    def capture(self, waveform, noise=.01, offset=125_000):
        iq = waveform * np.exp(2j * np.pi * offset * self.t)
        iq += noise * (self.rng.normal(size=iq.size) + 1j * self.rng.normal(size=iq.size))
        return Capture(iq.astype(np.complex64), self.RATE, 100e6 - offset, 100e6)

    def test_noise_is_not_assigned_a_modulation_or_encryption(self):
        result = analyze(self.capture(np.zeros(self.t.size)), 50_000)
        self.assertEqual(result.modulation, "Non determinata")
        self.assertEqual(result.encryption_status, "Indeterminabile")
        self.assertEqual(result.occupied_bandwidth_hz, 0)

    def test_cw_is_narrow_and_frequency_is_refined(self):
        result = analyze(self.capture(.4 * np.exp(2j * np.pi * 3600 * self.t)), 50_000)
        self.assertIn("CW", result.modulation)
        self.assertAlmostEqual(result.frequency_hz, 100e6 + 3600, delta=150)
        self.assertLess(result.occupied_bandwidth_hz, 1000)
        self.assertGreater(result.snr_db, 25)

    def test_am_sidebands_are_included(self):
        wave = .35 * (1 + .7 * np.cos(2 * np.pi * 3000 * self.t))
        result = analyze(self.capture(wave), 30_000)
        self.assertIn("AM", result.modulation)
        self.assertGreater(result.occupied_bandwidth_hz, 5900)
        self.assertLess(result.occupied_bandwidth_hz, 7000)

    def test_fm_has_frequency_variation(self):
        wave = .4 * np.exp(1j * 8 * np.sin(2 * np.pi * 1500 * self.t))
        result = analyze(self.capture(wave), 60_000)
        self.assertIn("FM", result.modulation)
        self.assertGreater(result.occupied_bandwidth_hz, 20_000)

    def test_fsk_has_two_frequency_levels(self):
        symbols = self.rng.choice([-1, 1], 100)
        frequency = np.repeat(symbols, 1000) * 12_000
        wave = .4 * np.exp(2j * np.pi * np.cumsum(frequency) / self.RATE)
        result = analyze(self.capture(wave), 60_000)
        self.assertIn("FSK", result.modulation)

    def test_bpsk_and_qpsk_are_not_reported_as_am(self):
        for angles in ([0, np.pi], [0, np.pi / 2, np.pi, 3 * np.pi / 2]):
            with self.subTest(angles=angles):
                symbols = np.exp(1j * self.rng.choice(angles, 1000))
                wave = .4 * np.repeat(symbols, 100)
                result = analyze(self.capture(wave, noise=.005), 60_000)
                self.assertIn("PSK", result.modulation)

    def test_ook_is_distinguished_from_phase_switching(self):
        wave = .4 * np.repeat(self.rng.choice([0, 1], 1000), 100)
        result = analyze(self.capture(wave, noise=.005), 60_000)
        self.assertIn("OOK", result.modulation)

    def test_strong_adjacent_signal_is_rejected(self):
        wave = .08 * (1 + .6 * np.cos(2 * np.pi * 3000 * self.t))
        wave = wave + .65 * np.exp(2j * np.pi * 240_000 * self.t)
        result = analyze(self.capture(wave, noise=.003), 30_000)
        self.assertIn("AM", result.modulation)
        self.assertLess(abs(result.frequency_hz - 100e6), 300)
        self.assertLess(result.occupied_bandwidth_hz, 7000)

    def test_wide_capture_output_is_bounded(self):
        result = analyze(self.capture(np.full(self.t.size, .4)), 50_000)
        self.assertLessEqual(len(result.constellation), 3000)
        self.assertLessEqual(len(result.time_s), 2200)
        self.assertEqual(len(result.time_s), len(result.envelope))
        self.assertEqual(len(result.time_s), len(result.instantaneous_frequency_hz))
        self.assertTrue(np.isfinite(result.spectrum_db).all())

    def test_late_burst_is_selected_over_stronger_early_neighbor(self):
        t = np.arange(self.RATE) / self.RATE
        late = (t >= .74) & (t < .99)
        early = t < .30
        target = .16 * late * np.exp(2j * np.pi * 128_600 * t)
        neighbor = .8 * early * np.exp(2j * np.pi * 365_000 * t)
        noise = .004 * (self.rng.normal(size=t.size) + 1j * self.rng.normal(size=t.size))
        cap = Capture((target + neighbor + noise).astype(np.complex64), self.RATE,
                      100e6 - 125_000, 100e6)
        result = analyze(cap, 50_000)
        self.assertGreater(result.metrics["selected_start_s"], .70)
        self.assertEqual(result.metrics["capture_duration_s"], 1.)
        self.assertLessEqual(result.metrics["analyzed_duration_s"], .25)
        self.assertAlmostEqual(result.frequency_hz, 100e6 + 3600, delta=150)
        self.assertIn("CW", result.modulation)
        self.assertTrue(any("Esaminata tutta" in note for note in result.notes))

    def test_long_noise_capture_remains_unknown_after_window_selection(self):
        noise = .01 * (self.rng.normal(size=self.RATE) + 1j * self.rng.normal(size=self.RATE))
        result = analyze(Capture(noise.astype(np.complex64), self.RATE,
                                 100e6 - 125_000, 100e6), 50_000)
        self.assertEqual(result.modulation, "Non determinata")
        self.assertEqual(result.encryption_status, "Indeterminabile")

    def test_invalid_inputs_raise_clear_errors(self):
        with self.assertRaises(ValueError):
            analyze(Capture(np.zeros(100), self.RATE, 100e6, 100e6))
        cap = self.capture(np.full(self.t.size, .4))
        cap.samples[10] = np.nan
        with self.assertRaises(ValueError):
            analyze(cap)
        with self.assertRaises(ValueError):
            analyze(self.capture(np.full(self.t.size, .4)), float("nan"))

    def test_requested_frequency_must_be_inside_capture(self):
        cap = self.capture(np.full(self.t.size, .4))
        cap.requested_hz += self.RATE
        with self.assertRaises(ValueError):
            analyze(cap)


if __name__ == "__main__":
    unittest.main()
