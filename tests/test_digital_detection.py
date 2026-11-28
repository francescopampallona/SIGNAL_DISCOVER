"""Waveform evidence does not assign service names or confirm a broadcast."""
import json
import unittest

import numpy as np

from signal_discover.digital_detection import inspect_digital, make_demo_capture
from signal_discover.models import Capture


def cp_signal(rate, useful, guard, seconds=.25, seed=74):
    """Independent Gaussian OFDM equivalent with an exactly copied prefix."""
    rng = np.random.default_rng(seed)
    count = int(rate * seconds)
    pieces = []
    for _ in range(count // (useful + guard) + 1):
        symbol = rng.normal(size=useful) + 1j * rng.normal(size=useful)
        pieces.append(np.r_[symbol[-guard:], symbol])
    return (.15 * np.concatenate(pieces)[:count]).astype(np.complex64)


class DigitalDetectionTests(unittest.TestCase):
    def test_dab_mode_i_cp_and_periodic_null_are_waveform_evidence_only(self):
        capture = make_demo_capture(192352000., "DAB")
        result = inspect_digital(capture, "DAB")
        self.assertTrue(result["detected"])
        self.assertEqual(result["standard_candidate"], "DAB")
        self.assertTrue(result["metrics"]["null_period_verified"])
        self.assertGreaterEqual(result["metrics"]["cp_windows"], 2)
        self.assertEqual(result["confidence"], "media")
        self.assertFalse(result["decoder_confirmed"])
        self.assertTrue(result["demo"])
        self.assertNotIn("services", result)
        self.assertNotIn("station_name", result)
        json.dumps(result)

    def test_dab_tolerates_offset_noise_quantization_and_multipath(self):
        capture = make_demo_capture(187072000., "DAB")
        n = np.arange(len(capture.samples))
        original = capture.samples
        capture.samples = original + .35 * np.r_[np.zeros(48, np.complex64), original[:-48]]
        capture.samples *= np.exp(2j * np.pi * 345 * n / capture.sample_rate).astype(np.complex64)
        rng = np.random.default_rng(373)
        capture.samples += .045 * (rng.standard_normal(len(n)) + 1j * rng.standard_normal(len(n)))
        capture.samples = (np.clip(np.round(capture.samples.real * 128), -128, 127)
                           + 1j * np.clip(np.round(capture.samples.imag * 128), -128, 127)) / 128
        result = inspect_digital(capture, "DAB")
        self.assertTrue(result["detected"])
        self.assertTrue(result["metrics"]["null_period_verified"])

    def test_mode_i_prefix_without_null_keeps_lower_confidence(self):
        samples = cp_signal(2048000, 2048, 504)
        result = inspect_digital(Capture(samples, 2048000, 250e6, 250e6), "DAB")
        self.assertTrue(result["detected"])
        self.assertFalse(result["metrics"]["null_period_verified"])
        self.assertEqual(result["confidence"], "bassa")
        self.assertFalse(result["decoder_confirmed"])

    def test_tv_8k_guard_one_eighth_is_detected_at_hardware_offset(self):
        capture = make_demo_capture(522e6, "DVB", duration_s=.2, sample_rate=20000000)
        result = inspect_digital(capture, "DVB")
        self.assertTrue(result["detected"])
        self.assertEqual(result["standard_candidate"], "DVB")
        self.assertAlmostEqual(result["metrics"]["useful_symbol_us"], 896.)
        self.assertAlmostEqual(result["metrics"]["guard_us"], 112.)
        self.assertEqual(result["hypothesis"], "OFDM compatibile con DVB-T/T2")
        self.assertFalse(result["decoder_confirmed"])

    def test_tv_cp_survives_receiver_dc_with_lo_one_mhz_above_channel(self):
        capture = make_demo_capture(602e6, "DVB", duration_s=.2, sample_rate=20000000)
        # Move the demo's -Fs/4 signal to -1 MHz, as in the real TV capture.
        # Receiver DC then lands at Nyquist after the 2-MS/s channel selection,
        # where it can survive the resampler and dominate every CP lag.
        n = np.arange(len(capture.samples))
        capture.samples *= (.08 * np.exp(2j * np.pi * 4e6 * n / capture.sample_rate)).astype(np.complex64)
        capture.center_hz = capture.requested_hz + 1e6
        clean = inspect_digital(capture, "DVB")
        capture.samples += np.complex64((-1.0 - 6.6j) / 128)
        first_sample = capture.samples[0]
        result = inspect_digital(capture, "DVB")
        self.assertTrue(clean["detected"])
        self.assertTrue(result["detected"])
        self.assertEqual(result["standard_candidate"], "DVB")
        self.assertAlmostEqual(result["metrics"]["useful_symbol_us"], 896.)
        self.assertAlmostEqual(result["metrics"]["guard_us"], 112.)
        self.assertLess(result["metrics"]["cp_background"], .1)
        self.assertAlmostEqual(result["metrics"]["cp_peak"], clean["metrics"]["cp_peak"], places=3)
        self.assertEqual(capture.samples[0], first_sample)
        self.assertFalse(result["decoder_confirmed"])

    def test_t2_timing_does_not_claim_t2_without_p1_l1(self):
        samples = cp_signal(8000000, 28672, 4256)
        result = inspect_digital(Capture(samples, 8000000, 626e6, 626e6), "DVB-T2")
        self.assertTrue(result["detected"])
        self.assertAlmostEqual(result["metrics"]["useful_symbol_us"], 3584.)
        self.assertAlmostEqual(result["metrics"]["guard_us"], 532.)
        self.assertEqual(result["hypothesis"], "OFDM compatibile con DVB-T/T2")
        self.assertFalse(result["decoder_confirmed"])

    def test_noise_cw_fm_and_periodic_power_dips_do_not_become_multiplexes(self):
        rate, count = 2048000, 512000
        t = np.arange(count) / rate
        rng = np.random.default_rng(493)
        noise = .15 * (rng.normal(size=count) + 1j * rng.normal(size=count))
        gated = noise.copy()
        gated[(t % .096) < .0013] *= .001
        fm = .3 * np.exp(1j * (55 * np.sin(2 * np.pi * 1000 * t)
                              + 4 * np.sin(2 * np.pi * 3100 * t)))
        for label, samples in (("noise", noise), ("CW", .4 * np.exp(2j * np.pi * 32417 * t)),
                               ("FM", fm), ("null-only noise", gated), ("silence", np.zeros(count, complex))):
            with self.subTest(label=label):
                result = inspect_digital(Capture(samples.astype(np.complex64), rate, 192352000, 192352000))
                self.assertFalse(result["detected"])
                self.assertIsNone(result["standard_candidate"])
                self.assertFalse(result["decoder_confirmed"])

    def test_input_validation_short_capture_and_json_safety(self):
        capture = Capture(np.ones(1000, np.complex64), 8000000, 192352000, 192352000)
        self.assertFalse(inspect_digital(capture)["detected"])
        with self.assertRaises(ValueError):
            inspect_digital(capture, "FM")
        capture.sample_rate = 48000
        with self.assertRaises(ValueError):
            inspect_digital(capture)
        capture.sample_rate = 8000000
        capture.center_hz += 8000000
        with self.assertRaises(ValueError):
            inspect_digital(capture)
        capture.center_hz = capture.requested_hz
        capture.samples = np.ones(400000, np.complex64)
        capture.samples[12] = np.nan
        with self.assertRaises(ValueError):
            inspect_digital(capture, "DAB")


if __name__ == "__main__":
    unittest.main()
