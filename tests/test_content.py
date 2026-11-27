from dataclasses import replace
import gc
import json
import threading
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from signal_discover import content
from signal_discover.analysis import AnalysisResult
from signal_discover.audio_content import AudioPreview
from signal_discover.discovery import ClassifiedSignal
from signal_discover.models import Candidate, Capture, CaptureConfig
from signal_discover.text_content import TextMessage
from signal_discover.video_content import VideoPreview


def record(label="FM / modulazione angolare possibile", bandwidth=20_000., demo=False):
    analysis = AnalysisResult(
        frequency_hz=144_801_250., occupied_bandwidth_hz=bandwidth, snr_db=25.,
        modulation=label, confidence="media", alternatives=[],
        encryption_status="Indeterminabile", encryption_reason="Nessun decoder",
        metrics={}, notes=[], spectrum_frequencies_hz=np.array([144_800_000.]),
        spectrum_db=np.array([-40.]), constellation=np.array([1 + 0j]),
        time_s=np.array([0.]), envelope=np.array([1.]), instantaneous_frequency_hz=np.array([0.]),
    )
    config = CaptureConfig(144_800_000., sample_rate=10_000_000, duration_s=.25,
                           lna_gain=24, vga_gain=32, tools_dir="C:/hackrf", serial="abc123",
                           demo=demo, bandwidth_hint_hz=bandwidth)
    return ClassifiedSignal(Candidate(config.frequency_hz, bandwidth, -40., -80., 40.),
                            analysis, config, "2026-11-27T12:00:00+00:00")


class ContentTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.iq = Capture(np.ones(8000, np.complex64), 8_000_000, 144_900_000.,
                          144_801_250., notes=["Acquisizione di prova"])
        self.audio = AudioPreview(np.ones(4800, np.float32) * .1, 48000,
                                  "Audio FM stretta (possibile)", "bassa", ["Ascolto indicativo"],
                                  {"rms": .1})
        self.message = TextMessage("AX.25 AFSK1200", "N0CALL", "APRS", "Testo verificato")
        self.video = VideoPreview([np.zeros((240, 320), np.uint8)], 25., "PAL", "media",
                                  ["Solo luminanza"], {"line_rate_hz": 15625.})
        self.capture = self.mock("backend.capture", return_value=self.iq)
        self.decode_video = self.mock("decode_analog_video", return_value=None)
        self.baseband = self.mock("fm_baseband", return_value=(np.zeros(4800, np.float32), 48000))
        self.decode_text = self.mock("decode_ax25", return_value=[])
        self.decode_audio = self.mock("demodulate_audio", return_value=self.audio)

    def mock(self, name, **kwargs):
        mocked = patch("signal_discover.content." + name, **kwargs)
        self.addCleanup(mocked.stop)
        return mocked.start()

    def assert_no_payload(self, result):
        self.assertIsNone(result.audio)
        self.assertIsNone(result.video)
        self.assertEqual(result.messages, [])

    def test_narrow_capture_preserves_device_settings_and_tunes_analysis_frequency(self):
        selected = record(demo=True)
        result = content.inspect_content(selected, self.stop)
        config, event = self.capture.call_args.args
        self.assertIs(event, self.stop)
        self.assertEqual((config.sample_rate, config.duration_s), (8_000_000, 2.))
        self.assertEqual(config.frequency_hz, selected.analysis.frequency_hz)
        self.assertEqual((config.tools_dir, config.serial, config.lna_gain, config.vga_gain, config.demo),
                         ("C:/hackrf", "abc123", 24, 32, True))
        config.validate()
        self.assertEqual(selected.capture_config.sample_rate, 10_000_000)
        self.assertEqual(selected.capture_config.duration_s, .25)
        self.assertIs(result.audio, self.audio)
        self.assertEqual(result.duration_s, .001)
        self.assertTrue(result.captured_at.endswith("+00:00"))
        self.assertIn("Acquisizione di prova", result.notes)
        self.assertEqual(result.summary()["source"], "demo")
        self.decode_video.assert_not_called()

    def test_broadcast_fm_preserves_enough_channel_bandwidth(self):
        content.inspect_content(record(bandwidth=90_000.), self.stop)
        self.assertEqual(self.capture.call_args.args[0].bandwidth_hint_hz, 200_000.)
        self.baseband.assert_called_once_with(self.iq, 200_000., output_rate=48000)
        self.decode_audio.assert_called_once_with(self.iq, "FM", 200_000.)

    def test_largest_bandwidth_measurement_selects_wide_capture(self):
        selected = record("AM possibile", bandwidth=30_000.)
        selected.analysis.occupied_bandwidth_hz = 6_000_000.
        self.decode_video.return_value = self.video
        result = content.inspect_content(selected, self.stop)
        config = self.capture.call_args.args[0]
        self.assertEqual((config.sample_rate, config.duration_s, config.bandwidth_hint_hz),
                         (20_000_000, .5, 6_000_000.))
        config.validate()
        self.assertIs(result.video, self.video)
        self.decode_video.assert_called_once_with(self.iq, "AM", 6_000_000.)
        self.baseband.assert_not_called()
        self.decode_text.assert_not_called()
        self.decode_audio.assert_not_called()

    def test_unrecognized_wide_video_falls_back_to_text_then_audio(self):
        events = []
        self.decode_video.side_effect = lambda *args: events.append("video")
        self.decode_text.side_effect = lambda *args: events.append("text") or []
        self.decode_audio.side_effect = lambda *args: events.append("audio") or self.audio
        result = content.inspect_content(record(bandwidth=1_000_000.), self.stop)
        self.assertEqual(events, ["video", "text", "audio"])
        self.assertIs(result.audio, self.audio)

    def test_verified_text_takes_precedence_over_audio(self):
        self.decode_text.return_value = [self.message]
        result = content.inspect_content(record(), self.stop)
        self.assertEqual(result.messages, [self.message])
        self.assertIn("Testo AX.25", result.label)
        self.assertIsNone(result.audio)
        self.decode_audio.assert_not_called()
        baseband, rate = self.baseband.return_value
        self.decode_text.assert_called_once_with(baseband, rate)

    def test_am_does_not_attempt_fm_text_decoder(self):
        result = content.inspect_content(record("AM possibile"), self.stop)
        self.assertIs(result.audio, self.audio)
        self.baseband.assert_not_called()
        self.decode_text.assert_not_called()
        self.decode_audio.assert_called_once_with(self.iq, "AM", 20_000.)

    def test_fsk_supports_verified_text_and_unrecognized_data_stays_unknown(self):
        self.decode_text.return_value = [self.message]
        result = content.inspect_content(record("FSK a due livelli possibile"), self.stop)
        self.assertEqual(result.messages, [self.message])
        self.decode_audio.assert_not_called()
        self.decode_text.return_value = []
        self.decode_audio.return_value = None
        result = content.inspect_content(record("FSK a due livelli possibile"), self.stop)
        self.assertEqual(result.label, "Contenuto non determinabile")
        self.assert_no_payload(result)
        self.assertTrue(any("non dimostra la cifratura" in note for note in result.notes))

    def test_unsupported_modulations_do_not_access_radio(self):
        for label in ("PSK possibile", "Portante / CW possibile", "ASK / OOK possibile", "Non determinata"):
            with self.subTest(label=label):
                result = content.inspect_content(record(label), self.stop)
                self.assert_no_payload(result)
                self.assertEqual(result.label, "Contenuto non determinabile")
                self.assertTrue(any("manca un decoder" in note for note in result.notes))
        self.capture.assert_not_called()
        self.decode_audio.assert_not_called()

    def test_cancelled_before_acquisition_does_not_access_radio(self):
        self.stop.set()
        result = content.inspect_content(record(), self.stop)
        self.assertTrue(result.cancelled)
        self.assert_no_payload(result)
        self.capture.assert_not_called()

    def test_cancelled_after_capture_skips_all_decoders(self):
        def acquire(*args):
            self.stop.set()
            return self.iq
        self.capture.side_effect = acquire
        result = content.inspect_content(record(bandwidth=1_000_000.), self.stop)
        self.assertTrue(result.cancelled)
        self.assert_no_payload(result)
        self.decode_video.assert_not_called()
        self.baseband.assert_not_called()

    def test_cancelled_decoder_results_are_never_published(self):
        for decoder, value, bandwidth in ((self.decode_video, self.video, 1_000_000.),
                                           (self.decode_text, [self.message], 20_000.),
                                           (self.decode_audio, self.audio, 20_000.)):
            with self.subTest(decoder=decoder):
                self.stop.clear()
                def cancel(*args, payload=value, **kwargs):
                    self.stop.set()
                    return payload
                decoder.side_effect = cancel
                try:
                    result = content.inspect_content(record(bandwidth=bandwidth), self.stop)
                    self.assertTrue(result.cancelled)
                    self.assert_no_payload(result)
                    self.assertEqual(result.label, "Analisi contenuto interrotta")
                finally:
                    decoder.side_effect = None

    def test_cancelled_fm_baseband_skips_text_and_audio_decoders(self):
        def cancel(*args, **kwargs):
            self.stop.set()
            return np.zeros(4800, np.float32), 48000
        self.baseband.side_effect = cancel
        result = content.inspect_content(record(), self.stop)
        self.assertTrue(result.cancelled)
        self.assert_no_payload(result)
        self.decode_text.assert_not_called()
        self.decode_audio.assert_not_called()

    def test_backend_cancellation_is_distinct_from_failure(self):
        self.capture.side_effect = content.backend.CancelledError("annullata")
        result = content.inspect_content(record(), self.stop)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.error, "")
        self.assert_no_payload(result)
        self.decode_audio.assert_not_called()

    def test_capture_and_decoder_errors_return_readable_unavailable_result(self):
        for target, failure in ((self.capture, OSError("USB scollegato")),
                                 (self.baseband, ValueError("IQ non valido")),
                                 (self.decode_audio, RuntimeError("Decoder non disponibile"))):
            with self.subTest(failure=failure):
                target.side_effect = failure
                result = content.inspect_content(record(), self.stop)
                self.assertEqual(result.error, str(failure))
                self.assertEqual(result.label, "Contenuto non disponibile")
                self.assertFalse(result.cancelled)
                self.assert_no_payload(result)
                target.side_effect = None

    def test_result_and_export_summary_do_not_retain_raw_iq(self):
        refs = []
        def acquire(*args):
            capture = replace(self.iq, samples=np.ones(80_000, np.complex64))
            refs.append(weakref.ref(capture.samples))
            return capture
        self.capture.side_effect = acquire
        result = content.inspect_content(record(), self.stop)
        for mocked in (self.capture, self.decode_video, self.baseband, self.decode_text, self.decode_audio):
            mocked.reset_mock()
        gc.collect()
        self.assertIsNone(refs[0]())
        result.messages = [self.message]
        result.video = self.video
        metadata = result.summary()
        encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
        self.assertLess(len(encoded), 4000)
        self.assertEqual(metadata["audio"]["samples"], 4800)
        self.assertEqual(metadata["video"]["frames"], 1)
        self.assertEqual(metadata["messages"][0]["text"], "Testo verificato")
        self.assertNotIn("serial", encoded)
        self.assertNotIn("samples_iq", encoded)
        self.assertNotIn("constellation", encoded)


if __name__ == "__main__":
    unittest.main()
