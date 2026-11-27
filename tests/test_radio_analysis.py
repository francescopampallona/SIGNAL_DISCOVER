from dataclasses import replace
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from signal_discover.radio_analysis import analysis_capture_config, analyze_with_gain_retry
from signal_discover.models import CaptureConfig


def result(snr=4, peak=.07, clipped=0, modulation="Non determinata"):
    return SimpleNamespace(snr_db=snr, modulation=modulation, notes=[],
                           metrics={"peak_component_fs": peak, "clipped_fraction": clipped})


class RadioAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = CaptureConfig(98.7e6, tools_dir="tools", serial="serial", bandwidth_hint_hz=20_000)
        self.stop = threading.Event()

    def test_broadcast_keeps_full_channel_even_for_quiet_narrow_sweep_peak(self):
        config = analysis_capture_config(self.config)
        self.assertEqual(config.bandwidth_hint_hz, 200_000)
        self.assertEqual(self.config.bandwidth_hint_hz, 20_000)
        outside = replace(self.config, frequency_hz=144.8e6)
        self.assertIs(analysis_capture_config(outside), outside)

    def test_weak_adc_retries_gain_once_and_keeps_improved_measurement_settings(self):
        first, second = result(), result(snr=12, peak=.35)
        analyzer = Mock(side_effect=[first, second])
        with patch("signal_discover.radio_analysis.backend.capture", return_value="new IQ") as capture:
            actual, config = analyze_with_gain_retry("old IQ", self.config, self.stop, analyzer)
        self.assertIs(actual, second)
        self.assertEqual((config.lna_gain, config.vga_gain), (32, 32))
        self.assertEqual((config.serial, config.tools_dir), ("serial", "tools"))
        self.assertEqual(self.config.lna_gain, 16)
        capture.assert_called_once_with(config, self.stop)
        self.assertTrue(actual.notes)

    def test_pilot_evidence_keeps_retry_even_with_conservative_snr_estimate(self):
        first, second = result(snr=12), result(snr=8, modulation="FM broadcast stereo (pilota 19 kHz rilevato)")
        with patch("signal_discover.radio_analysis.backend.capture", return_value="IQ"):
            actual, _ = analyze_with_gain_retry("IQ", self.config, self.stop, Mock(side_effect=[first, second]))
        self.assertIs(actual, second)

    def test_clipped_or_worse_retry_does_not_replace_first_capture(self):
        for second in (result(snr=30, clipped=.01), result(snr=3)):
            first = result()
            with patch("signal_discover.radio_analysis.backend.capture", return_value="IQ"):
                actual, config = analyze_with_gain_retry("IQ", self.config, self.stop, Mock(side_effect=[first, second]))
            self.assertIs(actual, first)
            self.assertIs(config, self.config)

    def test_no_retry_for_demo_outside_band_saturated_or_already_adjusted(self):
        for config, measured in ((replace(self.config, demo=True), result()),
                                 (replace(self.config, frequency_hz=145e6), result()),
                                 (self.config, result(peak=.4)),
                                 (self.config, result(clipped=.002)),
                                 (replace(self.config, lna_gain=32, vga_gain=32), result())):
            with patch("signal_discover.radio_analysis.backend.capture") as capture:
                analyze_with_gain_retry("IQ", config, self.stop, Mock(return_value=measured))
                capture.assert_not_called()

    def test_cancel_before_retry_never_starts_radio(self):
        self.stop.set()
        with patch("signal_discover.radio_analysis.backend.capture") as capture:
            analyze_with_gain_retry("IQ", self.config, self.stop, Mock(return_value=result()))
            capture.assert_not_called()
