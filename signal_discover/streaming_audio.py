"""Stateful AM/FM DSP and a bounded, nonblocking audio callback buffer.

The FIR resampler keeps causal history and its rational clock between calls;
there are no independently faded or normalized audio clips.
"""
from math import gcd
import threading

import numpy as np
from scipy import signal

from .fm_stereo import FMStereoDecoder


class StreamingResampler:
    """Causal polyphase FIR with an exact sample clock across arbitrary blocks."""
    def __init__(self, taps, up=1, down=1, dtype=np.float32):
        common = gcd(up, down)
        self.up, self.down = up // common, down // common
        self.taps = np.asarray(taps, dtype=np.float32)
        self.history = np.zeros((len(self.taps) - 1 + self.up - 1) // self.up, dtype=dtype)
        self.count = 0
        self.inverse = pow(self.up, -1, self.down) if self.down > 1 else 0

    def process(self, samples):
        samples = np.asarray(samples)
        if not len(samples):
            return np.empty(0, dtype=self.history.dtype)
        start = (self.count * self.up + self.down - 1) // self.down
        end = ((self.count + len(samples)) * self.up + self.down - 1) // self.down
        first = start * self.down - (self.count - len(self.history)) * self.up
        padding = (-first * self.inverse) % self.down
        combined = np.concatenate((np.zeros(padding, dtype=self.history.dtype), self.history, samples))
        filtered = signal.upfirdn(self.taps, combined, up=self.up, down=self.down)
        index = (padding * self.up + first) // self.down
        output = filtered[index:index + end - start].copy()
        if len(self.history):
            self.history[:] = combined[-len(self.history):]
        self.count += len(samples)
        return output


class StreamingDemodulator:
    """8 MS/s IQ -> 48 kHz audio; pilot-locked stereo for wide FM."""
    sample_rate = 8_000_000
    output_rate = 48_000

    def __init__(self, family, bandwidth_hint_hz, offset_hz):
        self.family = family.strip().upper()
        if self.family not in ("AM", "FM"):
            raise ValueError("L’ascolto continuo supporta modulazioni AM e FM.")
        if not np.isfinite(bandwidth_hint_hz) or bandwidth_hint_hz <= 0:
            raise ValueError("Banda audio non valida.")
        if not np.isfinite(offset_hz) or abs(offset_hz) != self.sample_rate / 4:
            raise ValueError("La sintonia live richiede un offset di Fs/4.")
        self.wide = self.family == "FM" and bandwidth_hint_hz >= 75_000
        self.channels = 2 if self.wide else 1
        self.mpx_rate = 400_000
        self.last_mpx = np.empty(0, np.float32)
        self.stereo = FMStereoDecoder() if self.wide else None
        self.metadata = dict(self.stereo.metadata) if self.wide else {}
        direction = -1 if offset_hz > 0 else 1
        self.oscillator = np.asarray([1, 1j * direction, -1, -1j * direction], np.complex64)
        self.phase = 0
        # Wide FM preserves sidebands from the 57-kHz RDS subcarrier as well
        # as stereo; >70 dB rejection at the 200-kHz decimation Nyquist edge.
        taps = signal.firwin(401, 150_000 if self.wide else 120_000,
                             fs=self.sample_rate, window=("kaiser", 8.))
        self.rf = StreamingResampler(taps, down=20, dtype=np.complex64)
        self.channel_rate = 400_000
        cutoff = 150_000 if self.wide else min(60_000, max(8_000, bandwidth_hint_hz * .65))
        self.channel_filter = signal.butter(6, cutoff, fs=self.channel_rate, output="sos").astype(np.float32)
        self.channel_state = np.zeros((len(self.channel_filter), 2), np.complex64)
        self.previous = None
        self.audio_filter = signal.butter(4, (50, 15000 if self.wide else 5000),
                                          btype="bandpass", fs=self.channel_rate, output="sos")
        self.audio_state = np.zeros((len(self.audio_filter), 2), np.float64)
        self.carrier_state = np.zeros(1, np.float64)
        self.carrier_alpha = float(np.exp(-1 / (self.channel_rate * .05)))
        self.deemphasis_b, self.deemphasis_a = signal.bilinear([1], [50e-6, 1], fs=self.channel_rate)
        self.deemphasis_state = np.zeros(1, np.float64)
        taps = signal.firwin(501, 21_000, fs=self.channel_rate * 3, window=("kaiser", 8.)) * 3
        self.audio = StreamingResampler(taps, up=3, down=25)
        self.audio_right = StreamingResampler(taps, up=3, down=25) if self.wide else None

    def process(self, iq):
        self.last_mpx = np.empty(0, np.float32)
        iq = np.asarray(iq, dtype=np.complex64)
        if iq.ndim != 1 or not np.isfinite(iq).all():
            raise ValueError("Campioni IQ live non validi.")
        if not len(iq):
            return np.empty((0, 2) if self.wide else 0, np.float32)
        mixed = np.empty_like(iq)
        for index in range(4):
            np.multiply(iq[index::4], self.oscillator[(self.phase + index) % 4], out=mixed[index::4])
        self.phase = (self.phase + len(iq)) % 4
        channel = self.rf.process(mixed)
        if not len(channel):
            return np.empty((0, 2) if self.wide else 0, np.float32)
        channel, self.channel_state = signal.sosfilt(self.channel_filter, channel, zi=self.channel_state)
        if self.family == "FM":
            previous = np.empty_like(channel)
            previous[0] = channel[0] if self.previous is None else self.previous
            previous[1:] = channel[:-1]
            self.previous = channel[-1]
            deviation = 75_000 if self.wide else 5_000
            baseband = np.angle(channel * np.conj(previous)) * (self.channel_rate / (2 * np.pi * deviation))
        else:
            envelope = abs(channel)
            carrier, self.carrier_state = signal.lfilter([1 - self.carrier_alpha],
                [1, -self.carrier_alpha], envelope, zi=self.carrier_state)
            # Do not amplify arbitrarily weak input to full loudness.
            baseband = envelope / np.maximum(carrier, .05)
        if self.wide:
            self.last_mpx = np.asarray(baseband, dtype=np.float32)
            stereo = self.stereo.process(self.last_mpx)
            self.metadata = dict(self.stereo.metadata)
            output = np.column_stack((self.audio.process(stereo[:, 0]),
                                      self.audio_right.process(stereo[:, 1])))
            return (.5 * np.tanh(output)).astype(np.float32)
        baseband, self.audio_state = signal.sosfilt(self.audio_filter, baseband, zi=self.audio_state)
        output = self.audio.process(baseband.astype(np.float32))
        return (.5 * np.tanh(output)).astype(np.float32)


class AudioRingBuffer:
    """Fixed storage; PortAudio callback never waits for its producer."""
    def __init__(self, capacity=24_000, channels=1):
        if channels not in (1, 2) or capacity < 1:
            raise ValueError("Buffer audio: 1 o 2 canali e capacità positiva.")
        self.channels = channels
        self.data = np.empty((capacity, channels), np.float32)
        self.read_position = 0
        self.available = 0
        self.lock = threading.Lock()
        self.volume = .25
        self.underruns = 0
        self.dropped_frames = 0
        self.played_frames = 0
        self.device_underflows = 0

    def write(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 1 and self.channels == 1:
            samples = samples[:, None]
        if samples.ndim != 2 or samples.shape[1] != self.channels:
            raise ValueError("Il numero di canali non corrisponde al buffer audio.")
        with self.lock:
            if len(samples) > len(self.data):
                self.dropped_frames += len(samples) - len(self.data)
                samples = samples[-len(self.data):]
            lost = max(0, self.available + len(samples) - len(self.data))
            self.dropped_frames += lost
            self.read_position = (self.read_position + lost) % len(self.data)
            self.available -= lost
            start = (self.read_position + self.available) % len(self.data)
            first = min(len(samples), len(self.data) - start)
        # Newly reserved free slots are invisible to the consumer until the
        # short commit below. NumPy copies release the GIL, so they must not
        # hold the callback's lock. There is exactly one producer.
        self.data[start:start + first] = samples[:first]
        self.data[:len(samples) - first] = samples[first:]
        with self.lock:
            self.available += len(samples)

    def callback(self, outdata, frames, timing, status):
        outdata.fill(0)
        if getattr(status, "output_underflow", False):
            self.device_underflows += 1
        if not self.lock.acquire(blocking=False):
            self.underruns += 1
            return
        try:
            count = min(frames, self.available)
            first = min(count, len(self.data) - self.read_position)
            outdata[:first] = self.data[self.read_position:self.read_position + first]
            outdata[first:count] = self.data[:count - first]
            outdata[:count] *= self.volume
            self.read_position = (self.read_position + count) % len(self.data)
            self.available -= count
            self.played_frames += count
            if count < frames:
                self.underruns += 1
        finally:
            self.lock.release()
