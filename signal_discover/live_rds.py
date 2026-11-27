"""Bounded asynchronous RDS decoding, isolated from live audio deadlines."""
from __future__ import annotations

from collections import deque
import math
import threading

import numpy as np


def _make_decoder(sample_rate):
    # Lazy import keeps worker/queue tests independent of the DSP implementation
    # and turns an unavailable decoder into an RDS status, not an audio failure.
    from .rds import RDSDecoder
    return RDSDecoder(sample_rate=sample_rate)


def _empty_metadata():
    return dict(pi=None, station_name=None, radio_text=None, synced=False, groups=0, valid_blocks=0)


def _metadata(result):
    """Keep only detached scalar metadata, never DSP buffers or arbitrary data."""
    if not isinstance(result, dict):
        raise ValueError("Il decoder RDS non ha restituito un dizionario.")
    text = {key: result.get(key) if isinstance(result.get(key), str) else None
            for key in ("pi", "station_name", "radio_text")}
    return dict(text, synced=bool(result.get("synced", False)),
                groups=max(0, int(result.get("groups", 0))),
                valid_blocks=max(0, int(result.get("valid_blocks", 0))))


class RDSWorker:
    """Start a daemon decoder immediately; feed/snapshot are safe from any thread.

    feed() never waits for queue space or decoding. It copies at most the queue's
    sample budget (max_blocks * 25 ms). Overflow drops the waiting backlog and
    starts a fresh decoder generation; station text from an older generation
    cannot subsequently reappear. close() waits at most one second for decoding.
    """

    def __init__(self, sample_rate=400000, max_blocks=40):
        if not isinstance(max_blocks, int) or isinstance(max_blocks, bool) or max_blocks < 1:
            raise ValueError("max_blocks deve essere un intero positivo.")
        if not math.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("Frequenza di campionamento RDS non valida.")
        self.sample_rate = sample_rate
        self.max_blocks = max_blocks
        self._max_samples = max(1, int(sample_rate * max_blocks / 40))
        self._condition = threading.Condition()
        self._queue = deque()
        self._queued_samples = 0
        self._generation = 0
        self._sequence = 0
        self._closed = False
        self._latest = _empty_metadata()
        self._dropped_blocks = 0
        self._errors = 0
        self._error = ""
        self._thread = threading.Thread(target=self._run, name="signal-discover-rds", daemon=True)
        self._thread.start()

    def _reset_locked(self):
        self._dropped_blocks += len(self._queue)
        self._queue.clear()
        self._queued_samples = 0
        self._generation += 1
        self._latest = _empty_metadata()

    def feed(self, mpx, discontinuity=False):
        """Enqueue detached real MPX samples; return False if closed or empty.

        An empty array with discontinuity=True still clears the prior station.
        Input validation errors are reported in snapshot(), keeping audio alive.
        """
        try:
            source = np.asarray(mpx)
            if source.ndim != 1 or np.iscomplexobj(source):
                raise ValueError("Servono campioni MPX reali monodimensionali.")
            truncated = source.size > self._max_samples
            samples = np.array(source[-self._max_samples:], dtype=np.float32, copy=True)
            if not np.isfinite(samples).all():
                raise ValueError("Campioni MPX non finiti.")
        except (TypeError, ValueError, OverflowError) as exc:
            with self._condition:
                if self._closed:
                    return False
                self._reset_locked()
                self._errors += 1
                self._error = str(exc)
            return False
        with self._condition:
            if self._closed:
                return False
            if not samples.size:
                if discontinuity:
                    self._reset_locked()
                return False
            overflow = len(self._queue) >= self.max_blocks or self._queued_samples + samples.size > self._max_samples
            if discontinuity or truncated or overflow:
                self._reset_locked()
            if truncated:
                self._dropped_blocks += 1
            self._sequence += 1
            self._queue.append((self._generation, self._sequence, samples))
            self._queued_samples += samples.size
            self._condition.notify()
            return True

    def snapshot(self):
        with self._condition:
            return dict(self._latest, dropped_blocks=self._dropped_blocks, errors=self._errors,
                        error=self._error, queued_blocks=len(self._queue))

    def _run(self):
        decoder = None
        previous_generation = -1
        previous_sequence = -1
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or bool(self._queue))
                if self._closed:
                    return
                generation, sequence, samples = self._queue.popleft()
                self._queued_samples -= samples.size
            try:
                if decoder is None or generation != previous_generation or sequence != previous_sequence + 1:
                    decoder = _make_decoder(self.sample_rate)
                result = _metadata(decoder.process(samples))
            except Exception as exc:
                decoder = None
                with self._condition:
                    if not self._closed and generation == self._generation:
                        self._reset_locked()
                        self._errors += 1
                        self._error = str(exc) or type(exc).__name__
            else:
                with self._condition:
                    if not self._closed and generation == self._generation:
                        self._latest = result
                        self._error = ""
            finally:
                previous_generation, previous_sequence = generation, sequence
                del samples

    def close(self):
        with self._condition:
            self._closed = True
            self._queue.clear()
            self._queued_samples = 0
            self._condition.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.)
        if self._thread.is_alive():
            with self._condition:
                self._error = self._error or "Decoder RDS in arresto."

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
