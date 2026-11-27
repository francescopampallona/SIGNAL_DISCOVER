import ctypes as ct
from ctypes import wintypes as wt
import io
import os
import threading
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
