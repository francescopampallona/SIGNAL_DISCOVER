import ctypes as ct
from ctypes import wintypes as wt
import io
import os
import socket
import threading
import time
import unittest
from unittest.mock import patch

from signal_discover.models import CaptureConfig
from signal_discover import tv_runtime as tv


def section(table, body):
    length = len(body) + 4
    result = bytes((table, 0xB0 | (length >> 8), length & 255)) + body
    return result + tv.section_crc(result).to_bytes(4, "big")


def packet(pid, payload, counter=0, start=True):
    payload = (b"\0" if start else b"") + payload
    assert len(payload) <= 184
    return bytes((0x47, (0x40 if start else 0) | (pid >> 8), pid & 255, 0x10 | counter)) + payload.ljust(184, b"\xff")


def tables(ca=False):
    pat = section(0, b"\x00\x01\xc1\0\0\x00\x2a\xe1\x00")
    pmt = section(2, b"\x00\x2a\xc1\0\0\xe1\x01\xf0\x00\x1b\xe1\x01\xf0\0\x0f\xe1\x02\xf0\0")
    descriptor = b"\x01\x03Rai\x08Rai Test"
    descriptor = b"\x48" + bytes((len(descriptor),)) + descriptor
    sdt = section(0x42, b"\x00\x01\xc1\0\0\x00\x01\xff\x00\x2a\xfc" +
                  bytes((0x90 if ca else 0x80, len(descriptor))) + descriptor)
    return pat, pmt, sdt


class TVRuntimeTests(unittest.TestCase):
    def test_native_command_has_full_channel_rate_filter_and_signed_iq(self):
        config = CaptureConfig(602e6, lna_gain=40, vga_gain=32, serial="selected")
        bridge = tv._NativeIQBridge(config, threading.Event())
        try:
            command = tv._command(config, "stream.ts", 12, bridge=bridge)
            self.assertEqual(command[1:5], ["decode", "radio", "--radio", "net"])
            self.assertIn("--offset=-1000000", command)
            self.assertEqual(command[command.index("--freq") + 1], "603.000000")
            self.assertEqual(command[command.index("--radio-rate") + 1], "20")
            self.assertEqual(command[command.index("--net-iq") + 1], "int8")
            self.assertEqual(bridge.config.serial, "selected")
            self.assertEqual((bridge.config.lna_gain, bridge.config.vga_gain), (40, 32))
            self.assertEqual(bridge.snapshot()["baseband_filter_hz"], 15000000)
        finally:
            bridge.close()

    def test_native_bridge_transfers_signed_bytes_unchanged_and_reports_adc(self):
        bridge = tv._NativeIQBridge(CaptureConfig(602e6), threading.Event())
        try:
            port = int(bridge.url.rsplit(":", 1)[1])
            with socket.create_connection(("127.0.0.1", port), timeout=1) as client:
                self.assertTrue(bridge.connected.wait(1))
                payload = bytes(range(256)) * 64
                bridge._put(payload)
                received = bytearray()
                while len(received) < len(payload):
                    received.extend(client.recv(len(payload) - len(received)))
                self.assertEqual(received, payload)
                self.assertEqual(bridge.snapshot()["iq_dropped_bytes"], 0)
                self.assertIn("adc_rms_ac_counts", bridge.snapshot())
        finally:
            bridge.close()
        self.assertFalse(bridge.thread.is_alive())

    def test_native_iq_queue_is_bounded_and_reports_loss(self):
        bridge = tv._NativeIQBridge(CaptureConfig(602e6), threading.Event())
        try:
            bridge._put(b"\0" * (65 * tv.IQ_BLOCK))
            self.assertEqual(bridge.queue.qsize(), 64)
            self.assertEqual(bridge.dropped_bytes, tv.IQ_BLOCK)
            with self.assertRaisesRegex(RuntimeError, "campioni persi"):
                bridge.check()
        finally:
            bridge.close()

    def test_native_device_uses_explicit_offset_and_preserves_cleanup_error(self):
        class Receiver:
            def __init__(self, config, callback):
                self.config = config
                self.error = ""
                self.is_streaming = False
            def start(self):
                self.is_streaming = True
            def close(self):
                self.is_streaming = False
                self.error = "USB release failed"

        bridge = tv._NativeIQBridge(CaptureConfig(602e6), threading.Event(), Receiver)
        try:
            bridge.start_receiver()
            self.assertEqual(bridge.native.center_hz, 603e6)
            self.assertEqual(bridge.native.baseband_filter_hz, 15e6)
            self.assertEqual(bridge.native.config.sample_rate, 20e6)
        finally:
            self.assertEqual(bridge.close(), "USB release failed")

    def test_native_watchdog_detects_stall_after_samples_already_arrived(self):
        class Receiver:
            def __init__(self, config, callback):
                self.error = ""
                self.is_streaming = True
            def start(self):
                pass
            def close(self):
                self.is_streaming = False

        bridge = tv._NativeIQBridge(CaptureConfig(602e6), threading.Event(), Receiver)
        try:
            with patch.object(tv.time, "monotonic", return_value=100):
                bridge.start_receiver()
                bridge._put(b"\x01\x02" * 100)
            with patch.object(tv.time, "monotonic", return_value=102.9):
                bridge.check()
            with patch.object(tv.time, "monotonic", return_value=103.1):
                with self.assertRaisesRegex(RuntimeError, "oltre 3 secondi"):
                    bridge.check()
            with patch.object(tv.time, "monotonic", return_value=103.2):
                bridge._put(b"\x01\x02" * 100)
                bridge.check()
        finally:
            bridge.close()

    def test_diagnostic_distinguishes_adc_saturation_and_underused_adc(self):
        result = tv._result(tv.TransportServices(), [])
        tv._with_hardware(result, {"iq_bytes": 40000000, "adc_rms_ac_counts": .5}, final=True)
        self.assertIn("molto basso", result["message"])
        self.assertEqual(result["hardware_stats"]["iq_bytes"], 40000000)
        tv._with_hardware(result, {"iq_bytes": 40000000, "adc_clip_fraction": .1}, final=True)
        self.assertIn("saturo", result["message"])

    def test_services_come_from_crc_checked_actual_transport_tables(self):
        reader = tv.TransportServices()
        pat, pmt, sdt = tables()
        data = packet(0, pat) + packet(0x100, pmt) + packet(0x11, sdt)
        for offset in range(0, len(data), 37):
            reader.feed(data[offset:offset + 37])
        self.assertEqual(reader.services(), [{"id": 42, "label": "Rai Test", "provider": "Rai",
                                             "kind": "video", "encrypted": False}])

    def test_bad_crc_and_other_multiplex_names_are_not_used(self):
        reader = tv.TransportServices()
        pat, pmt, sdt = tables()
        broken = bytearray(sdt)
        broken[-1] ^= 1
        reader.feed(packet(0, pat) + packet(0x100, pmt) + packet(0x11, broken))
        self.assertEqual(reader.services()[0]["label"], "Servizio 42")
        other = section(0x46, sdt[3:-4])
        reader.feed(packet(0x11, other, counter=1))
        self.assertEqual(reader.services()[0]["label"], "Servizio 42")

    def test_sdt_ca_flag_is_exposed(self):
        reader = tv.TransportServices()
        pat, pmt, sdt = tables(ca=True)
        reader.feed(packet(0, pat) + packet(0x100, pmt) + packet(0x11, sdt))
        self.assertTrue(reader.services()[0]["encrypted"])

    def test_missing_continuation_does_not_join_damaged_section(self):
        reader = tv.TransportServices()
        pat, pmt, sdt = tables()
        reader.feed(packet(0, pat) + packet(0x100, pmt))
        # A deliberately long SDT spans two packets; a CC jump discards it.
        body = sdt[3:-4] + b"\xff" * 190
        long_sdt = section(0x42, body)
        reader.feed(packet(0x11, long_sdt[:183]))
        reader.feed(packet(0x11, long_sdt[183:], counter=2, start=False))
        self.assertNotIn(42, reader.metadata)

    def test_system_requires_decoder_lock_instead_of_attempt_name(self):
        reader = tv.TransportServices()
        self.assertEqual(tv._result(reader, ["DVB-T2, L1 lost"])["system"], "DVB-T/T2")
        self.assertEqual(tv._result(reader, ["1.0 s: DVB-T2, L1 read, MER 21.0 dB"])["system"], "DVB-T2")
        self.assertFalse(tv._result(reader, ["1.0 s: DVB-T2, L1 read"])["confirmed"])

    def test_reports_actual_decoder_progress_instead_of_requested_rf_duration(self):
        result = tv._result(tv.TransportServices(), [
            "4.0 s: 20 symbols, TPS searching", "9.0 s: 20 symbols, TPS searching",
            "Tempo di ricerca esaurito; nessun aggancio completo se mancano i programmi."])
        tv._with_hardware(result, {"iq_bytes": 590000000, "adc_rms_ac_counts": 8}, final=True)
        self.assertEqual(result["decoder_processed_s"], 9.)
        self.assertTrue(result["decoder_timed_out"])
        self.assertIn("incompleta", result["message"])

    def test_command_is_receive_only_and_does_not_enable_amp(self):
        command = tv._command(CaptureConfig(522e6), "stream.ts", 12)
        self.assertEqual(command[1:3], ["decode", "hackrf"])
        self.assertNotIn("--amp", command)
        self.assertIn("522.000000", command)
        self.assertNotIn("capture", command)
        with self.assertRaises(ValueError):
            tv._command(CaptureConfig(522e6, demo=True), "stream.ts", 12)

    def test_multiple_or_wrong_hackrf_is_rejected(self):
        with patch.object(tv.backend, "check_device", return_value="Serial number: aaaa\nSerial number: bbbb"):
            with self.assertRaisesRegex(RuntimeError, "un solo HackRF"):
                tv._check_single_device(CaptureConfig(522e6))
        with patch.object(tv.backend, "check_device", return_value="Serial number: aaaa"):
            with self.assertRaisesRegex(RuntimeError, "seriale configurato"):
                tv._check_single_device(CaptureConfig(522e6, serial="bbbb"))

    def test_cancelled_probe_does_not_open_hardware(self):
        stop = threading.Event()
        stop.set()
        with patch.object(tv, "available", return_value=True), patch.object(tv, "_check_single_device") as check:
            result = tv.probe(CaptureConfig(522e6), stop)
        check.assert_not_called()
        self.assertFalse(result["confirmed"])

    @unittest.skipUnless(os.name == "nt", "Windows sparse spool")
    def test_callback_failure_terminates_decoder_and_removes_spool(self):
        class Process:
            def __init__(self, command, **kwargs):
                self.path = command[-1]
                self.stdout = io.StringIO("DVB-T2, L1 read\n")
                self.terminated = False
                with open(self.path, "wb") as output:
                    output.write(packet(0, tables()[0]))

            def poll(self):
                return 0 if self.terminated else None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

        created = []
        def spawn(*args, **kwargs):
            created.append(Process(*args, **kwargs))
            return created[-1]

        def broken_callback(_status):
            raise RuntimeError("Media player stopped")

        with patch.object(tv, "available", return_value=True), patch.object(tv.subprocess, "Popen", side_effect=spawn):
            with self.assertRaisesRegex(RuntimeError, "Media player stopped"):
                tv._run(CaptureConfig(522e6), threading.Event(), broken_callback, None,
                        on_ts=lambda _data: None, check_device=False)
        self.assertTrue(created[0].terminated)
        self.assertFalse(os.path.exists(created[0].path))

    @unittest.skipUnless(os.name == "nt", "Windows NTFS sparse file")
    def test_sparse_spool_frees_consumed_storage_without_interrupting_writer(self):
        spool = tv._SparseStream()
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCompressedFileSizeW.argtypes = [wt.LPCWSTR, ct.POINTER(wt.DWORD)]
        kernel.GetCompressedFileSizeW.restype = wt.DWORD
        payload = bytes(range(256)) * 32768
        try:
            with open(spool.name, "wb", buffering=0) as writer:
                writer.write(payload)
                received = bytearray()
                while len(received) < len(payload):
                    received.extend(spool.read())
                self.assertEqual(received, payload)
                high = wt.DWORD()
                allocated = kernel.GetCompressedFileSizeW(spool.name, ct.byref(high)) + (high.value << 32)
                self.assertLess(allocated, 1024 * 1024)
                self.assertEqual(os.path.getsize(spool.name), len(payload))
                writer.write(b"still-live")
                self.assertEqual(spool.read(), b"still-live")
        finally:
            spool.close()
        self.assertFalse(os.path.exists(spool.name))


if __name__ == "__main__":
    unittest.main()
