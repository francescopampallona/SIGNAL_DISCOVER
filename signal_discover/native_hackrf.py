"""Binary-only Windows RX through libhackrf, avoiding CRT stdout translation.

ABI and lifecycle reference:
https://github.com/greatscottgadgets/hackrf/blob/master/host/libhackrf/src/hackrf.h
Callbacks copy only the valid bytes and never call back into libhackrf.
The owning worker must call close(), including after a callback error.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import replace
import os
from pathlib import Path
import threading
from typing import Callable

from . import backend
from .models import CaptureConfig


class _Transfer(ct.Structure):
    _fields_ = [("device", ct.c_void_p), ("buffer", ct.POINTER(ct.c_uint8)),
                ("buffer_length", ct.c_int), ("valid_length", ct.c_int),
                ("rx_ctx", ct.c_void_p), ("tx_ctx", ct.c_void_p)]


_RXCallback = ct.CFUNCTYPE(ct.c_int, ct.POINTER(_Transfer))  # libhackrf uses __cdecl.
_SESSION_LOCK = threading.Lock()
_MAX_TRANSFER_BYTES = 16 * 1024 * 1024


def _load_library(tools_dir):
    if os.name != "nt":
        raise RuntimeError("Il ricevitore nativo è previsto per Windows.")
    directory = (Path(tools_dir).expanduser().resolve() if tools_dir.strip() else
                 Path(backend.find_tool("hackrf_transfer")).resolve().parent)
    library_path = directory / "hackrf-0.dll"
    if not library_path.is_file():
        raise RuntimeError(f"hackrf-0.dll non trovata nella cartella HackRF: {directory}")
    cookie = os.add_dll_directory(str(directory))
    try:
        return ct.CDLL(str(library_path)), cookie
    except OSError:
        cookie.close()
        raise


def _bind_library(library):
    device = ct.c_void_p
    signatures = {
        "hackrf_init": [], "hackrf_exit": [],
        "hackrf_open": [ct.POINTER(device)], "hackrf_close": [device],
        "hackrf_set_sample_rate": [device, ct.c_double],
        "hackrf_set_baseband_filter_bandwidth": [device, ct.c_uint32],
        "hackrf_set_freq": [device, ct.c_uint64],
        "hackrf_set_lna_gain": [device, ct.c_uint32],
        "hackrf_set_vga_gain": [device, ct.c_uint32],
        "hackrf_set_amp_enable": [device, ct.c_uint8],
        "hackrf_set_antenna_enable": [device, ct.c_uint8],
        "hackrf_start_rx": [device, _RXCallback, ct.c_void_p],
        "hackrf_stop_rx": [device], "hackrf_is_streaming": [device],
    }
    for name, arguments in signatures.items():
        try:
            function = getattr(library, name)
        except AttributeError as exc:
            raise RuntimeError(f"La DLL HackRF non espone {name}.") from exc
        function.argtypes, function.restype = arguments, ct.c_int
    if hasattr(library, "hackrf_open_by_serial"):
        library.hackrf_open_by_serial.argtypes = [ct.c_char_p, ct.POINTER(device)]
        library.hackrf_open_by_serial.restype = ct.c_int
    if hasattr(library, "hackrf_error_name"):
        library.hackrf_error_name.argtypes = [ct.c_int]
        library.hackrf_error_name.restype = ct.c_char_p


class NativeReceiver:
    """A single receive-only libhackrf session, owned by one worker thread.

    ``config.frequency_hz`` is the requested target. ``center_hz`` includes
    the same Fs/4 offset used by ordinary captures. ``on_data`` receives an
    immutable copy of interleaved signed 8-bit IQ bytes on the USB callback
    thread; it should enqueue promptly and must not touch Tk or this receiver.
    """

    def __init__(self, config: CaptureConfig, on_data: Callable[[bytes], None]):
        self.config = replace(config)
        self.config.validate()
        if self.config.demo:
            raise ValueError("La modalità demo non usa il ricevitore USB nativo.")
        if not callable(on_data):
            raise TypeError("on_data deve essere una funzione.")
        self.center_hz = backend._capture_center(self.config)
        # BT/baseband values from hackrf.h. Match the documented <= .75 Fs
        # default explicitly, including 6 MHz at the live path's 8 MS/s.
        filter_mhz = (1.75, 2.5, 3.5, 5., 5.5, 6., 7., 8., 9., 10., 12., 14., 15., 20., 24., 28.)
        self.baseband_filter_hz = max(int(value * 1e6) for value in filter_mhz
                                     if value * 1e6 <= self.config.sample_rate * .75)
        self.error = ""
        self._on_data = on_data
        self._library = None
        self._directory_cookie = None
        self._device = ct.c_void_p()
        self._initialized = False
        self._rx_attempted = False
        self._started = False
        self._closed = False
        self._accepting = False
        self._locked = False
        self._callback = _RXCallback(self._receive)

    def _error_text(self, operation, code):
        detail = ""
        if self._library is not None and hasattr(self._library, "hackrf_error_name"):
            value = self._library.hackrf_error_name(code)
            if value:
                detail = value.decode("ascii", errors="replace")
        return f"{operation}: {detail or 'errore HackRF'} ({code})"

    def _check(self, operation, *args):
        code = int(getattr(self._library, operation)(*args))
        if code != 0:
            raise RuntimeError(self._error_text(operation, code))

    def start(self):
        if self._closed:
            raise RuntimeError("Il ricevitore nativo è già chiuso.")
        if self._started:
            return self
        if not _SESSION_LOCK.acquire(blocking=False):
            raise RuntimeError("Un altro ricevitore nativo sta già usando libhackrf.")
        self._locked = True
        try:
            self._library, self._directory_cookie = _load_library(self.config.tools_dir)
            _bind_library(self._library)
            self._check("hackrf_init")
            self._initialized = True
            serial = self.config.serial.strip()
            if serial:
                if not hasattr(self._library, "hackrf_open_by_serial"):
                    raise RuntimeError("La DLL non consente di selezionare HackRF per seriale.")
                self._check("hackrf_open_by_serial", serial.encode("ascii"), ct.byref(self._device))
            else:
                self._check("hackrf_open", ct.byref(self._device))
            if not self._device.value:
                raise RuntimeError("HackRF ha restituito un handle USB nullo.")
            self._check("hackrf_set_sample_rate", self._device, float(self.config.sample_rate))
            self._check("hackrf_set_baseband_filter_bandwidth", self._device, self.baseband_filter_hz)
            self._check("hackrf_set_freq", self._device, int(round(self.center_hz)))
            self._check("hackrf_set_lna_gain", self._device, int(self.config.lna_gain))
            self._check("hackrf_set_vga_gain", self._device, int(self.config.vga_gain))
            self._check("hackrf_set_amp_enable", self._device, 0)
            self._check("hackrf_set_antenna_enable", self._device, 0)
            self._accepting = True
            self._rx_attempted = True
            self._check("hackrf_start_rx", self._device, self._callback, None)
            self._started = True
            return self
        except BaseException:
            self.close()
            raise

    def _receive(self, pointer):
        if not self._accepting:
            return 1
        try:
            if not pointer:
                raise ValueError("Trasferimento USB nullo.")
            transfer = pointer.contents
            count = transfer.valid_length
            if count < 0 or count > transfer.buffer_length or count > _MAX_TRANSFER_BYTES:
                raise ValueError("Lunghezza del trasferimento USB non valida.")
            if count:
                if not transfer.buffer:
                    raise ValueError("Buffer USB nullo.")
                self._on_data(ct.string_at(transfer.buffer, count))
            return 0 if self._accepting else 1
        except BaseException as exc:
            # Exceptions must not escape a foreign callback. The owner observes
            # error/is_streaming and performs stop_rx outside the USB thread.
            self.error = f"Ricezione IQ nativa: {exc or type(exc).__name__}"
            self._accepting = False
            return 1

    @property
    def is_streaming(self):
        if self._closed or not self._started or not self._device.value or not self._accepting:
            return False
        code = int(self._library.hackrf_is_streaming(self._device))
        if code == 1:  # HACKRF_TRUE, not HACKRF_SUCCESS.
            return True
        if code < 0 and not self.error:
            self.error = self._error_text("hackrf_is_streaming", code)
        return False

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._accepting = False
        # Continue every cleanup step even if an earlier USB operation failed.
        operations = []
        if self._device.value:
            if self._rx_attempted:
                operations.append(("hackrf_stop_rx", (self._device,)))
            operations.append(("hackrf_close", (self._device,)))
        if self._initialized:
            operations.append(("hackrf_exit", ()))
        for operation, args in operations:
            try:
                self._check(operation, *args)
            except Exception as exc:
                if not self.error:
                    self.error = str(exc)
        self._device = ct.c_void_p()
        self._initialized = False
        self._started = False
        if self._directory_cookie is not None:
            try:
                self._directory_cookie.close()
            except Exception as exc:
                if not self.error:
                    self.error = str(exc)
            finally:
                self._directory_cookie = None
        if self._locked:
            _SESSION_LOCK.release()
            self._locked = False

    def __enter__(self):
        return self.start()

    def __exit__(self, *_args):
        self.close()
