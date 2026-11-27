"""Receive DVB-T/T2 with the pinned, local DecDVB-T Windows receiver.

Only ``decode`` is invoked. IQ stays in the receiver; the MPEG transport
stream uses a temporary sparse spool: consumed blocks are released while
the decoder writes, so listening does not accumulate a recording.
Services are accepted from CRC-checked PAT/PMT/SDT, not from the tuning plan.
"""
from __future__ import annotations

from collections import deque
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import tempfile
import time

from . import backend


EXECUTABLE = Path(__file__).resolve().parents[1] / "tools" / "decdvbt" / "decdvbt.exe"


def available():
    return os.name == "nt" and EXECUTABLE.is_file()


def _crc_table():
    result = []
    for value in range(256):
        value <<= 24
        for _ in range(8):
            value = ((value << 1) ^ (0x04C11DB7 if value & 0x80000000 else 0)) & 0xFFFFFFFF
        result.append(value)
    return tuple(result)


_CRC_TABLE = _crc_table()


def section_crc(data):
    value = 0xFFFFFFFF
    for byte in data:
        value = ((value << 8) ^ _CRC_TABLE[((value >> 24) ^ byte) & 255]) & 0xFFFFFFFF
    return value


def _text(data):
    # DVB strings are commonly UTF-8 or ISO-8859 with a leading selector.
    # Default ISO-6937's ASCII subset covers Italian service names; preserve
    # unknown high bytes rather than discarding an otherwise valid service.
    if not data:
        return ""
    if data[0] == 0x15:
        return data[1:].decode("utf-8", "replace").strip()
    if data[0] == 0x11:
        return data[1:].decode("utf-16-be", "replace").strip()
    if data[0] == 0x10 and len(data) >= 3 and data[1] == 0:
        try:
            return data[3:].decode(f"iso8859-{data[2]}", "replace").strip()
        except LookupError:
            data = data[3:]
    elif 1 <= data[0] <= 11:
        try:
            return data[1:].decode(f"iso8859-{data[0] + 4}", "replace").strip()
        except LookupError:
            data = data[1:]
    return data.decode("latin-1", "replace").strip()


def _descriptors(data):
    position = 0
    while position + 2 <= len(data):
        tag, length = data[position:position + 2]
        end = position + 2 + length
        if end > len(data):
            return
        yield tag, data[position + 2:end]
        position = end


class TransportServices:
    """Small bounded PSI/SI reader; damaged sections never become identities."""

    def __init__(self):
        self.pending = bytearray()
        self.sections = {}
        self.continuity = {}
        self.programs = {}
        self.metadata = {}
        self.streams = {}
        self.encrypted = set()
        self.packets = 0

    def feed(self, data):
        self.pending.extend(data)
        while len(self.pending) >= 188:
            if self.pending[0] != 0x47:
                candidate = self.pending.find(0x47, 1)
                if candidate < 0:
                    self.pending.clear()
                    return
                del self.pending[:candidate]
                continue
            packet = bytes(self.pending[:188])
            del self.pending[:188]
            if packet[1] & 0x80:
                continue
            self.packets += 1
            pid = ((packet[1] & 31) << 8) | packet[2]
            if pid not in (0, 0x11) and pid not in self.programs.values():
                continue
            control = (packet[3] >> 4) & 3
            if control not in (1, 3) or packet[3] & 0xC0:
                continue
            offset = 4 if control == 1 else 5 + packet[4]
            if offset >= 188:
                continue
            counter = packet[3] & 15
            previous = self.continuity.get(pid)
            if previous == counter:
                continue  # a retransmitted transport packet
            if previous is not None and counter != (previous + 1) % 16:
                self.sections.pop(pid, None)
            self.continuity[pid] = counter
            payload = packet[offset:]
            if packet[1] & 0x40:
                pointer = payload[0]
                if pointer + 1 > len(payload):
                    self.sections.pop(pid, None)
                    continue
                if pid in self.sections and pointer:
                    self.sections[pid].extend(payload[1:1 + pointer])
                    self._consume(pid)
                self.sections[pid] = bytearray(payload[1 + pointer:])
            elif pid in self.sections:
                self.sections[pid].extend(payload)
            self._consume(pid)

    def _consume(self, pid):
        buf = self.sections.get(pid)
        while buf is not None and len(buf) >= 3:
            if buf[0] == 0xFF:
                buf.clear()
                return
            length = 3 + ((buf[1] & 15) << 8) + buf[2]
            if length < 12 or length > 4096:
                buf.clear()
                return
            if len(buf) < length:
                return
            data = bytes(buf[:length])
            del buf[:length]
            if data[1] & 0x80 and data[5] & 1 and section_crc(data) == 0:
                self._section(pid, data)

    def _section(self, pid, data):
        if pid == 0 and data[0] == 0:
            for offset in range(8, len(data) - 7, 4):
                sid = int.from_bytes(data[offset:offset + 2], "big")
                if sid:
                    self.programs[sid] = ((data[offset + 2] & 31) << 8) | data[offset + 3]
        elif pid == 0x11 and data[0] == 0x42:  # actual TS only, not other multiplexes
            offset = 11
            while offset + 5 <= len(data) - 4:
                sid = int.from_bytes(data[offset:offset + 2], "big")
                length = ((data[offset + 3] & 15) << 8) | data[offset + 4]
                end = offset + 5 + length
                if end > len(data) - 4:
                    break
                if data[offset + 3] & 0x10:
                    self.encrypted.add(sid)
                for tag, value in _descriptors(data[offset + 5:end]):
                    if tag == 0x48 and len(value) >= 3:
                        provider_length = value[1]
                        name_at = 2 + provider_length
                        if name_at < len(value):
                            size = value[name_at]
                            if name_at + 1 + size <= len(value):
                                self.metadata[sid] = (_text(value[name_at + 1:name_at + 1 + size]),
                                                      _text(value[2:name_at]), value[0])
                offset = end
        elif data[0] == 2 and len(data) >= 16:
            sid = int.from_bytes(data[3:5], "big")
            if self.programs.get(sid) != pid:
                return
            info_length = ((data[10] & 15) << 8) | data[11]
            offset = 12 + info_length
            if offset > len(data) - 4:
                return
            types = []
            ca = any(tag == 9 for tag, _ in _descriptors(data[12:offset]))
            while offset + 5 <= len(data) - 4:
                stream_type = data[offset]
                length = ((data[offset + 3] & 15) << 8) | data[offset + 4]
                end = offset + 5 + length
                if end > len(data) - 4:
                    return
                descriptors = list(_descriptors(data[offset + 5:end]))
                ca |= any(tag == 9 for tag, _ in descriptors)
                types.append(stream_type)
                # AC-3/E-AC-3 are carried as private elementary streams.
                if stream_type == 6 and any(tag in (0x6A, 0x7A) for tag, _ in descriptors):
                    types.append(0x81)
                offset = end
            self.streams[sid] = types
            if ca:
                self.encrypted.add(sid)

    def services(self):
        results = []
        for sid, types in sorted(self.streams.items()):
            label, provider, _ = self.metadata.get(sid, (f"Servizio {sid}", "", 0))
            video = any(value in (1, 2, 0x10, 0x1B, 0x24, 0x33) for value in types)
            audio = any(value in (3, 4, 0x0F, 0x11, 0x81, 0x87) for value in types)
            results.append({"id": sid, "label": label, "provider": provider,
                            "kind": "video" if video else "audio" if audio else "data",
                            "encrypted": sid in self.encrypted})
        return results


class _SparseStream:
    """Bounded physical disk spool; preserve the decoder's sequential offset.

    The unmodified Rust receiver uses CREATE_ALWAYS, which cannot open Windows
    named pipes. NTFS sparse holes let us consume its file continuously without
    retaining old transport data or periodically restarting the RF receiver.
    """

    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("Il ricevitore TV installato richiede Windows x64.")
        self.directory = tempfile.TemporaryDirectory(prefix="signal-discover-tv-")
        self.name = str(Path(self.directory.name) / "live.ts")
        self.file = None
        self.handle = None
        self.offset = 0
        self.released = 0
        self.lib = ct.WinDLL("kernel32", use_last_error=True)
        self.lib.DeviceIoControl.argtypes = [wt.HANDLE, wt.DWORD, wt.LPVOID, wt.DWORD,
                                            wt.LPVOID, wt.DWORD, ct.POINTER(wt.DWORD), wt.LPVOID]
        self.lib.DeviceIoControl.restype = wt.BOOL

    def _control(self, code, data=None):
        count = wt.DWORD()
        if not self.lib.DeviceIoControl(self.handle, code, ct.byref(data) if data is not None else None,
                                        ct.sizeof(data) if data is not None else 0,
                                        None, 0, ct.byref(count), None):
            raise ct.WinError(ct.get_last_error())

    def read(self):
        if self.file is None:
            try:
                self.file = open(self.name, "r+b", buffering=0)
            except FileNotFoundError:
                return b""
            import msvcrt
            self.handle = msvcrt.get_osfhandle(self.file.fileno())
            try:
                self._control(0x900C4)  # FSCTL_SET_SPARSE
            except OSError as exc:
                raise RuntimeError("Il flusso TV richiede una cartella temporanea su NTFS con file sparse.") from exc
        if os.fstat(self.file.fileno()).st_size - self.offset > 64 * 1024 * 1024:
            raise RuntimeError("Il lettore TV non tiene il passo: buffer di 64 MB esaurito.")
        data = self.file.read(262144)
        self.offset += len(data)
        end = self.offset // 65536 * 65536
        if end - self.released >= 4 * 1024 * 1024:
            class Range(ct.Structure):
                _fields_ = [("FileOffset", ct.c_int64), ("BeyondFinalZero", ct.c_int64)]
            # This offset precedes all future decoder writes. Clearing it
            # releases disk clusters, not the sequential file position.
            self._control(0x980C8, Range(self.released, end))  # FSCTL_SET_ZERO_DATA
            self.released = end
        return data

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
        self.directory.cleanup()


def _command(config, output_path, seconds, source="hackrf"):
    config.validate()
    if config.demo:
        raise ValueError("La ricezione TV richiede il segnale reale, non la modalità Demo.")
    return [str(EXECUTABLE), "decode", source, "--freq", f"{config.frequency_hz / 1e6:.6f}",
            "--bandwidth", "8", "--seconds", str(seconds), "--lna", str(config.lna_gain),
            "--vga", str(config.vga_gain), "--progress", "--drop-errors", "-o", output_path]


def _check_single_device(config):
    info = backend.check_device(config.tools_dir, config.serial)
    serials = re.findall(r"Serial number:\s*([0-9a-fA-F]+)", info, flags=re.I)
    if len(serials) != 1:
        raise RuntimeError("Il decoder TV richiede un solo HackRF collegato; non seleziona il seriale nella CLI.")
    if config.serial and serials[0].lower() != config.serial.strip().lower():
        raise RuntimeError("Il solo HackRF collegato non corrisponde al seriale configurato.")


def _result(reader, lines, cancelled=False):
    services = reader.services()
    transcript = "\n".join(lines)
    t2_lock = re.search(r"DVB-T2, L1 read\b|^DVB-T2 lock:", transcript, flags=re.M)
    t_lock = re.search(r"TPS in sync\b|^TPS: (?:QPSK|16QAM|64QAM|16-QAM|64-QAM)", transcript, flags=re.M)
    system = "DVB-T2" if t2_lock else "DVB-T" if t_lock else "DVB-T/T2"
    providers = sorted({entry["provider"] for entry in services if entry["provider"]})
    return {"confirmed": bool(services), "system": system, "services": services,
            "name": " / ".join(providers),
            "message": (f"{len(services)} programmi decodificati" if services else
                        "Ricerca interrotta" if cancelled else "Nessun programma decodificato"),
            "detail": transcript[-12000:], "packets": reader.packets, "sample_rate": 10_000_000}


def _run(config, stop, on_update, timeout_s, on_ts=None, source="hackrf", check_device=True):
    if not available():
        raise RuntimeError("Decoder TV mancante: esegui tools/install_decdvbt.py.")
    if stop.is_set():
        return _result(TransportServices(), [], True)
    if check_device:
        _check_single_device(config)
    reader, lines, messages = TransportServices(), deque(maxlen=100), queue.Queue(maxsize=128)
    pipe = _SparseStream()
    process = None
    log_thread = None
    started = time.monotonic()
    changed = None
    last_publish = 0.
    try:
        command = _command(config, pipe.name, timeout_s if timeout_s else 1e12, source)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1,
                                   **backend._process_options())

        def logs():
            for line in process.stdout:
                try:
                    messages.put_nowait(line.strip())
                except queue.Full:
                    pass

        log_thread = threading.Thread(target=logs, name="DVB decoder status", daemon=True)
        log_thread.start()
        while not stop.is_set():
            while True:
                try:
                    lines.append(messages.get_nowait())
                except queue.Empty:
                    break
            data = pipe.read()
            if data:
                reader.feed(data)
                if on_ts:
                    on_ts(data)
            now = time.monotonic()
            if now - last_publish >= .5:
                status = _result(reader, lines)
                signature = (status["detail"], repr(status["services"]))
                if on_update and (on_ts is not None or signature != changed):
                    on_update(status)
                    changed = signature
                last_publish = now
                # A probe completes as soon as every current PMT has an SDT name.
                if timeout_s and reader.programs and len(reader.streams) == len(reader.programs) and all(
                        sid in reader.metadata for sid in reader.programs):
                    break
            if process.poll() is not None:
                # Drain bytes already committed to the spool before reporting.
                if not data:
                    break
            if timeout_s and now - started >= timeout_s + 3:
                lines.append("Tempo di ricerca esaurito; nessun aggancio completo se mancano i programmi.")
                break
            if not data:
                stop.wait(.015)
        returncode = process.poll()
        if returncode not in (None, 0) and not stop.is_set():
            raise RuntimeError("DecDVB-T: " + ("\n".join(lines)[-5000:] or f"uscita {returncode}"))
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            if log_thread:
                log_thread.join(timeout=1)
            process.stdout.close()
        pipe.close()
    while not messages.empty():
        lines.append(messages.get_nowait())
    return _result(reader, lines, stop.is_set())


def probe(config, stop, on_update=None, timeout_s=12):
    """Blocking worker entry point. Stops early when complete service tables arrive."""
    timeout_s = float(timeout_s)
    if not 1 <= timeout_s <= 120:
        raise ValueError("La ricerca TV deve durare fra 1 e 120 secondi per canale.")
    return _run(config, stop, on_update, timeout_s)


def play(config, service_id, stop, on_update=None, on_ts=None):
    """Send the whole live multiplex to on_ts; the media player selects service_id."""
    if not 1 <= int(service_id) <= 65535:
        raise ValueError("Identificatore programma TV non valido.")
    if on_ts is None:
        raise ValueError("Manca il lettore del flusso TV.")
    return _run(config, stop, on_update, None, on_ts)
