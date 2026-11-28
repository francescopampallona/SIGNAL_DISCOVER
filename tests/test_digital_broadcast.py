import threading
import unittest
from unittest.mock import Mock, patch

from signal_discover import digital_broadcast as digital
from signal_discover.digital_channels import DAB_CHANNELS, LOCAL_DAB, LOCAL_TV, PROFILES
from signal_discover.models import CaptureConfig


class DigitalSearchTests(unittest.TestCase):
    def test_frequency_plan_has_correct_dab_raster_and_local_uhf(self):
        frequencies = {entry.channel: entry.frequency_hz for entry in DAB_CHANNELS}
        self.assertEqual(len(frequencies), 38)
        self.assertEqual(frequencies["7C"], 192352000)
        self.assertEqual(frequencies["6D"], 187072000)
        self.assertEqual(frequencies["12D"], 229072000)
        self.assertEqual([entry.frequency_hz for entry in LOCAL_TV], [514e6, 522e6, 602e6, 626e6])

    def test_no_lock_does_not_assign_expected_rai_names_or_services(self):
        runtime = Mock()
        runtime.probe.return_value = {"message": "Nessun aggancio", "services": [], "confirmed": False}
        updates = []
        config = CaptureConfig(98e6, lna_gain=32, vga_gain=30, serial="test")
        with patch.object(digital, "_runtime", return_value=runtime):
            result = digital.search(next(iter(PROFILES)), config, threading.Event(), updates.append)
        self.assertEqual(len(result["results"]), 6)
        for row in result["results"]:
            self.assertEqual(row["name"], "")
            self.assertEqual(row["services"], [])
            self.assertFalse(row["confirmed"])
        used = [call.args[0] for call in runtime.probe.call_args_list]
        self.assertEqual([entry.frequency_hz for entry in used], [entry.frequency_hz for entry in LOCAL_DAB + LOCAL_TV])
        self.assertTrue(all((entry.lna_gain, entry.vga_gain, entry.serial) == (32, 30, "test") for entry in used))
        self.assertEqual(updates[-1]["progress"], 1.)

    def test_failure_does_not_hide_other_channels_and_stop_prevents_next_tune(self):
        stop = threading.Event()
        calls = []
        def probe(config, _stop, update, timeout_s):
            calls.append(config.frequency_hz)
            if len(calls) == 1:
                raise RuntimeError("decoder mancante")
            stop.set()
            return {"message": "interrotto"}
        with patch.object(digital, "_runtime", return_value=Mock(probe=probe)):
            result = digital.search(next(iter(PROFILES)), CaptureConfig(98e6), stop, lambda row: None)
        self.assertTrue(result["cancelled"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["results"][0]["error"], "decoder mancante")

    def test_playback_rejects_demo_unknown_service_and_conditional_access(self):
        args = (CaptureConfig(98e6), threading.Event(), lambda row: None, lambda frame: None, lambda: .2)
        with self.assertRaisesRegex(ValueError, "demo"):
            digital.receive({"demo": True}, {"id": 1}, *args)
        with self.assertRaisesRegex(ValueError, "multiplex"):
            digital.receive({"services": []}, {"id": 1}, *args)
        with self.assertRaisesRegex(ValueError, "condizionato"):
            digital.receive({"services": [{"id": 1, "encrypted": True}]}, {"id": 1}, *args)

    def test_low_gain_retry_is_bounded_and_playback_uses_discovered_gain(self):
        service = dict(id="0x1234", label="Received", kind="audio")
        def probe(config, stop, update, timeout_s):
            return dict(confirmed=config.lna_gain == 32, services=[service] if config.lna_gain == 32 else [])
        runtime = Mock(probe=Mock(side_effect=probe))
        config = CaptureConfig(98e6, lna_gain=16, vga_gain=16)
        with patch.object(digital, "_runtime", return_value=runtime):
            found = digital.search("Rai · radio DAB+", config, threading.Event(), lambda row: None)
            self.assertEqual(runtime.probe.call_count, 4)
            result = found["results"][0]
            self.assertEqual(result["receiver_gains"], dict(lna=32, vga=32))
            self.assertEqual(len(result["attempts"]), 2)
            digital.receive(result, service, config, threading.Event(), lambda row: None, lambda frame: None, lambda: .2)
        self.assertEqual(runtime.receive.call_args.args[0].lna_gain, 32)
        self.assertEqual((config.lna_gain, config.vga_gain), (16, 16))

    def test_received_services_are_preserved_and_dab_selects_actual_id(self):
        service = {"id": "0x1234", "label": "Servizio ricevuto", "kind": "audio"}
        result = dict(frequency_hz=192352000, family="DAB", services=[service])
        runtime = Mock()
        stop = threading.Event()
        with patch.object(digital, "_runtime", return_value=runtime):
            digital.receive(result, service, CaptureConfig(98e6, demo=True), stop,
                            lambda row: None, lambda frame: None, lambda: .2)
        call = runtime.receive.call_args
        self.assertFalse(call.args[0].demo)
        self.assertEqual(call.args[0].frequency_hz, 192352000)
        self.assertEqual(call.args[1], service)
        self.assertIs(call.args[2], stop)

    def test_clipping_never_triggers_a_higher_gain_retry(self):
        runtime = Mock()
        runtime.probe.return_value = dict(confirmed=False, services=[], adc_clip_fraction=.1)
        with patch.object(digital, "_runtime", return_value=runtime):
            found = digital.search("Rai · radio DAB+", CaptureConfig(98e6), threading.Event(), lambda row: None)
        self.assertEqual(runtime.probe.call_count, 2)
        self.assertTrue(all(len(row["attempts"]) == 1 for row in found["results"]))


if __name__ == "__main__":
    unittest.main()
