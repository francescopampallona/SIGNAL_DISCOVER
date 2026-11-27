import unittest

import numpy as np

from signal_discover.analysis import analyze
from signal_discover.broadcast_fm import measure_broadcast_fm
from signal_discover.models import Capture


class BroadcastFMTests(unittest.TestCase):
    RATE = 1_000_000

    def make_capture(self, pilot=True, fading=False, frequency=98.7e6):
        rng = np.random.default_rng(293)
        t = np.arange(250_000) / self.RATE
        program = 26_000 * np.sin(2 * np.pi * 1200 * t) + 11_000 * np.sin(2 * np.pi * 3700 * t)
        if pilot:
            program += 6750 * np.sin(2 * np.pi * 19_000 * t)
            program += 8000 * np.sin(2 * np.pi * 2400 * t) * np.cos(2 * np.pi * 38_000 * t)
        envelope = .25 * (1 + .55 * np.sin(2 * np.pi * 31 * t)) if fading else .25
        iq = envelope * np.exp(2j * np.pi * (np.cumsum(program) / self.RATE + 125_000 * t))
        iq += .008 * (rng.normal(size=t.size) + 1j * rng.normal(size=t.size))
        return Capture(iq.astype(np.complex64), self.RATE, frequency - 125_000, frequency)

    def test_stereo_pilot_recovers_station_with_amplitude_fading(self):
        result = analyze(self.make_capture(fading=True), bandwidth_hint_hz=25_000)
        self.assertEqual(result.modulation, "FM broadcast stereo (pilota 19 kHz rilevato)")
        self.assertEqual(result.metrics["fm_pilot_detected"], 1.)
        self.assertGreater(result.metrics["fm_pilot_contrast_db"], 15)
        self.assertEqual(result.metrics["fm_channel_bandwidth_hz"], 200_000.)
        self.assertAlmostEqual(result.metrics["fm_pilot_frequency_hz"], 19_000, delta=100)
        self.assertEqual(result.encryption_status, "Indeterminabile")

    def test_mono_has_explicit_lower_confidence_without_invented_pilot(self):
        result = analyze(self.make_capture(pilot=False), bandwidth_hint_hz=25_000)
        self.assertEqual(result.modulation, "FM broadcast mono possibile")
        self.assertEqual(result.confidence, "bassa")
        self.assertEqual(result.metrics["fm_pilot_detected"], 0.)

    def test_noise_in_broadcast_band_is_not_identified_from_frequency(self):
        rng = np.random.default_rng(887)
        samples = .04 * (rng.normal(size=250_000) + 1j * rng.normal(size=250_000))
        result = analyze(Capture(samples.astype(np.complex64), self.RATE, 98.575e6, 98.7e6), 25_000)
        self.assertEqual(result.modulation, "Non determinata")
        self.assertEqual(result.metrics["fm_pilot_detected"], 0.)

    def test_19khz_am_tone_is_not_mistaken_for_fm_stereo(self):
        t = np.arange(250_000) / self.RATE
        samples = .25 * (1 + .5 * np.sin(2 * np.pi * 19_000 * t)) * np.exp(2j * np.pi * 125_000 * t)
        result = analyze(Capture(samples.astype(np.complex64), self.RATE, 98.575e6, 98.7e6), 50_000)
        self.assertEqual(result.metrics["fm_pilot_detected"], 0.)
        self.assertNotIn("broadcast", result.modulation)

    def test_out_of_broadcast_band_preserves_generic_family(self):
        result = analyze(self.make_capture(frequency=145e6), bandwidth_hint_hz=200_000)
        self.assertNotIn("broadcast", result.modulation)
        self.assertNotIn("fm_pilot_detected", result.metrics)

    def test_short_or_narrow_iq_cannot_claim_pilot(self):
        self.assertFalse(measure_broadcast_fm(np.ones(1000, complex), 400_000).stereo_pilot)
        self.assertFalse(measure_broadcast_fm(np.ones(100_000, complex), 100_000).stereo_pilot)


if __name__ == "__main__":
    unittest.main()
