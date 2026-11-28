import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from signal_discover import dab_runtime
from signal_discover.models import CaptureConfig


class DabRuntimeTests(unittest.TestCase):
    def test_noise_without_fic_services_is_not_confirmed(self):
        found = dab_runtime.parse_mux({"ensemble": {"label": {"label": ""}},
                                       "demodulator": {"snr": 30}}, 192352000)
        self.assertFalse(found["confirmed"])
        self.assertEqual(found["services"], [])

    def test_fic_id_label_codec_and_access_flag(self):
        found = dab_runtime.parse_mux({"ensemble": {"id": "0x1234", "label": {"label": "Rai"}},
            "services": [{"sid": "0xE001", "label": {"label": "Radio Uno"}, "audiolevel": {},
                          "dls": {"label": "Notizie"}, "components": [
                              {"primary": True, "transportmode": "audio", "ascty": "DAB+",
                               "caflag": True, "subchannel": {"bitrate": 80}}]}]}, 192352000)
        self.assertTrue(found["confirmed"])
        service = found["services"][0]
        self.assertEqual(service["id"], "0xe001")
        self.assertEqual(service["codec"], "DAB+ / HE-AAC")
        self.assertEqual(service["dynamic_label"], "Notizie")
        self.assertTrue(service["audio_ready"])
        self.assertTrue(service["encrypted"])
        self.assertEqual(found["name"], "Rai")

    def test_iq_conversion_preserves_clock_and_filter_across_blocks(self):
        rng = np.random.default_rng(4)
        iq = rng.integers(-30, 31, size=(50000, 2), dtype=np.int8).tobytes()
        continuous = dab_runtime.DabIQConverter(-2000000).process(iq)
        converter = dab_runtime.DabIQConverter(-2000000)
        # Odd splits also exercise the byte held until its matching Q arrives.
        pieces = [iq[a:b] for a, b in zip([0, 733, 27514, 61017], [733, 27514, 61017, len(iq)])]
        divided = b"".join(converter.process(part) for part in pieces)
        self.assertEqual(continuous, divided)
        self.assertEqual(len(continuous) // 2, 12800)

    def test_zero_iq_has_the_rtl_tcp_neutral_byte_value(self):
        encoded = dab_runtime.DabIQConverter(-2000000).process(bytes(10000))
        self.assertTrue(encoded)
        self.assertEqual(set(encoded), {128})

    def test_both_hardware_offset_signs_preserve_frequency_and_iq_order(self):
        count = 125000
        n = np.arange(count)
        for offset in (-2000000, 2000000):
            # The received carrier lies at offset+100kHz before translation.
            x = 40 * np.exp(2j * np.pi * (offset + 100000) * n / 8000000)
            raw = np.column_stack((np.rint(x.real), np.rint(x.imag))).astype(np.int8).tobytes()
            encoded = dab_runtime.DabIQConverter(offset).process(raw)
            values = np.frombuffer(encoded, np.uint8).reshape(-1, 2).astype(np.float32) - 128
            baseband = values[200:, 0] + 1j * values[200:, 1]
            phase = np.unwrap(np.angle(baseband).astype(np.float64))
            frequency = np.polyfit(np.arange(len(phase)), phase, 1)[0] * 2048000 / (2 * np.pi)
            self.assertAlmostEqual(frequency, 100000, delta=5)
            self.assertAlmostEqual(float(np.sqrt(np.mean(abs(baseband) ** 2))), 40, delta=.5)

    def test_usb_stop_is_an_error_not_no_signal(self):
        session = dab_runtime._Session(CaptureConfig(192352000), threading.Event())
        session.started = True
        session.native = SimpleNamespace(error="", is_streaming=False)
        with self.assertRaisesRegex(RuntimeError, "interrotto"):
            session.check()

    def test_cleanup_still_terminates_decoder_when_usb_close_fails(self):
        session = dab_runtime._Session(CaptureConfig(192352000), threading.Event())
        session.native = Mock()
        session.native.close.side_effect = RuntimeError("USB disconnected")
        session.process = Mock()
        session.process.poll.return_value = None
        session.listener = Mock()
        session.close()
        session.process.terminate.assert_called_once()
        session.listener.close.assert_called_once()
        self.assertTrue(session.closed.is_set())

    def test_native_cleanup_error_is_reported_after_closing_other_resources(self):
        session = dab_runtime._Session(CaptureConfig(192352000), threading.Event())
        session.native = SimpleNamespace(close=lambda: None, error="hackrf_close failed")
        session.process = Mock()
        session.process.poll.return_value = None
        with self.assertRaisesRegex(RuntimeError, "hackrf_close failed"):
            session.__exit__(None, None, None)
        session.process.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
