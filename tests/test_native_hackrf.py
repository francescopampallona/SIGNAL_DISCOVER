"""Exercise the libhackrf ABI/lifecycle with a fake DLL, without USB access."""
import ctypes as ct
import gc
import unittest
from unittest.mock import Mock, patch

from signal_discover.models import CaptureConfig
from signal_discover.native_hackrf import NativeReceiver, _RXCallback, _Transfer


class FakeFunction:
    def __init__(self, dll, name, result=0):
        self.dll, self.name, self.result = dll, name, result
        self.handler = None

    def __call__(self, *args):
        self.dll.calls.append((self.name, args))
        return self.handler(*args) if self.handler is not None else self.result


class FakeDLL:
    def __init__(self):
        self.calls = []
        names = ("init", "exit", "open", "open_by_serial", "close", "set_sample_rate", "set_freq",
                 "set_baseband_filter_bandwidth",
                 "set_lna_gain", "set_vga_gain", "set_amp_enable", "set_antenna_enable", "start_rx",
                 "stop_rx", "is_streaming", "error_name")
        for name in names:
            setattr(self, "hackrf_" + name, FakeFunction(self, "hackrf_" + name))
        self.hackrf_open.handler = self.open
        self.hackrf_open_by_serial.handler = lambda serial, pointer: self.open(pointer)
        self.hackrf_start_rx.handler = self.start
        self.hackrf_is_streaming.result = 1
        self.hackrf_error_name.result = b"FAKE_USB_ERROR"
        self.callback = None

    @staticmethod
    def open(pointer):
        ct.cast(pointer, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(1234)
        return 0

    def start(self, device, callback, context):
        self.callback = callback
        return 0

    def emit(self, raw, valid_length=None, buffer_length=None, null=False):
        buffer = ct.create_string_buffer(raw)
        transfer = _Transfer(ct.c_void_p(1234), None if null else ct.cast(buffer, ct.POINTER(ct.c_uint8)),
                             len(raw) if buffer_length is None else buffer_length,
                             len(raw) if valid_length is None else valid_length, None, None)
        return self.callback(ct.pointer(transfer))

    def named(self, name):
        return [args for operation, args in self.calls if operation == "hackrf_" + name]


class NativeReceiverTests(unittest.TestCase):
    def receiver(self, dll, callback=None, serial=""):
        cookie = Mock()
        patcher = patch("signal_discover.native_hackrf._load_library", return_value=(dll, cookie))
        patcher.start()
        self.addCleanup(patcher.stop)
        receiver = NativeReceiver(CaptureConfig(100.1e6, serial=serial, lna_gain=24, vga_gain=30), callback or Mock())
        self.addCleanup(receiver.close)
        return receiver, cookie

    def test_binary_callback_preserves_every_byte_and_valid_length(self):
        dll, received = FakeDLL(), []
        receiver, cookie = self.receiver(dll, received.append, serial="abcd1234")
        with receiver:
            self.assertTrue(receiver.is_streaming)
            gc.collect()
            raw = bytes(range(256)) * 3
            self.assertEqual(dll.emit(raw, valid_length=513), 0)
            self.assertEqual(received, [raw[:513]])
            self.assertEqual(len(received[0]), 513)
            self.assertEqual(dll.named("open_by_serial")[0][0], b"abcd1234")
            self.assertEqual(dll.named("set_freq")[0][1], 102_100_000)
            self.assertEqual(receiver.center_hz, 102_100_000)
            self.assertEqual(dll.named("set_sample_rate")[0][1], 8_000_000.)
            self.assertEqual(dll.named("set_baseband_filter_bandwidth")[0][1], 6_000_000)
            operations = [name for name, _ in dll.calls]
            self.assertLess(operations.index("hackrf_set_sample_rate"), operations.index("hackrf_set_baseband_filter_bandwidth"))
            self.assertEqual(dll.named("set_lna_gain")[0][1], 24)
            self.assertEqual(dll.named("set_vga_gain")[0][1], 30)
            self.assertEqual(dll.named("set_amp_enable")[0][1], 0)
            self.assertEqual(dll.named("set_antenna_enable")[0][1], 0)
            self.assertEqual(dll.hackrf_start_rx.argtypes, [ct.c_void_p, _RXCallback, ct.c_void_p])
            self.assertEqual(dll.hackrf_set_sample_rate.argtypes[1], ct.c_double)
            self.assertEqual(dll.hackrf_set_freq.argtypes[1], ct.c_uint64)
        self.assertFalse(receiver.is_streaming)
        self.assertEqual([name for name, _ in dll.calls][-3:], ["hackrf_stop_rx", "hackrf_close", "hackrf_exit"])
        receiver.close()
        self.assertEqual(len(dll.named("close")), 1)
        cookie.close.assert_called_once_with()
        self.assertEqual(dll.emit(b"\n\r"), 1)
        self.assertEqual(len(received), 1)

    def test_callback_exception_becomes_error_without_unwinding_into_c(self):
        dll = FakeDLL()
        receiver, _ = self.receiver(dll, Mock(side_effect=ValueError("queue consumer failed")))
        receiver.start()
        self.assertEqual(dll.emit(b"\x00\x01"), 1)
        self.assertIn("queue consumer failed", receiver.error)
        self.assertFalse(receiver.is_streaming)
        self.assertEqual(dll.named("stop_rx"), [], "USB callback must not call stop_rx")
        receiver.close()
        self.assertEqual(len(dll.named("stop_rx")), 1)

    def test_invalid_transfer_lengths_and_null_buffers_stop_safely(self):
        for kwargs in ({"valid_length": -1}, {"valid_length": 3}, {"valid_length": 1, "null": True},
                       {"valid_length": 20_000_000, "buffer_length": 20_000_000}):
            with self.subTest(kwargs=kwargs):
                dll = FakeDLL()
                receiver, _ = self.receiver(dll)
                receiver.start()
                self.assertEqual(dll.emit(b"\0\1", **kwargs), 1)
                self.assertTrue(receiver.error)
                receiver.close()

    def test_partial_start_failures_release_device_library_and_dll_directory(self):
        for failing in ("init", "open", "set_sample_rate", "set_baseband_filter_bandwidth", "set_freq", "set_lna_gain", "set_vga_gain",
                        "set_amp_enable", "set_antenna_enable", "start_rx"):
            with self.subTest(failing=failing):
                dll = FakeDLL()
                function = getattr(dll, "hackrf_" + failing)
                function.handler, function.result = None, -1000
                receiver, cookie = self.receiver(dll)
                with self.assertRaisesRegex(RuntimeError, "FAKE_USB_ERROR"):
                    receiver.start()
                self.assertFalse(receiver.is_streaming)
                self.assertEqual(len(dll.named("exit")), 0 if failing == "init" else 1)
                self.assertEqual(len(dll.named("close")), 0 if failing in ("init", "open") else 1)
                self.assertEqual(len(dll.named("stop_rx")), 1 if failing == "start_rx" else 0)
                cookie.close.assert_called_once_with()

    def test_cleanup_continues_after_stop_failure_and_releases_session_lock(self):
        dll = FakeDLL()
        receiver, cookie = self.receiver(dll)
        receiver.start()
        dll.hackrf_stop_rx.result = -1000
        cookie.close.side_effect = OSError("DLL directory already removed")
        receiver.close()
        self.assertIn("hackrf_stop_rx", receiver.error)
        self.assertEqual(len(dll.named("close")), 1)
        self.assertEqual(len(dll.named("exit")), 1)
        next_receiver, _ = self.receiver(FakeDLL())
        next_receiver.start()
        self.assertTrue(next_receiver.is_streaming)

    def test_streaming_uses_true_value_and_exposes_usb_errors(self):
        dll = FakeDLL()
        receiver, _ = self.receiver(dll)
        self.assertFalse(receiver.is_streaming)
        receiver.start()
        dll.hackrf_is_streaming.result = 0
        self.assertFalse(receiver.is_streaming)
        dll.hackrf_is_streaming.result = -1000
        self.assertFalse(receiver.is_streaming)
        self.assertIn("hackrf_is_streaming", receiver.error)

    def test_serial_never_falls_back_to_an_unselected_device(self):
        dll = FakeDLL()
        del dll.hackrf_open_by_serial
        receiver, _ = self.receiver(dll, serial="required")
        with self.assertRaisesRegex(RuntimeError, "seriale"):
            receiver.start()
        self.assertFalse(dll.named("open"))
        self.assertEqual(len(dll.named("exit")), 1)

    def test_only_one_native_receiver_can_initialize_library_at_a_time(self):
        first, _ = self.receiver(FakeDLL())
        first.start()
        second, _ = self.receiver(FakeDLL())
        with self.assertRaisesRegex(RuntimeError, "altro ricevitore"):
            second.start()
        first.close()
        second.start()
        self.assertTrue(second.is_streaming)


if __name__ == "__main__":
    unittest.main()
