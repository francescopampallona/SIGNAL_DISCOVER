"""Continuous pilot-locked FM stereo multiplex decoder.

ITU-R BS.450-4 section 2.2 specifies M=(L+R)/2, S=(L-R)/2, a 19 kHz
pilot and its phase-coherent 38 kHz suppressed subcarrier. Europe uses
50 microsecond deemphasis. Pilot presence is a receiver lock indication,
not a claim that the programme currently contains different L/R material.
https://www.itu.int/rec/R-REC-BS.450-4-201910-I/en
"""
import math

import numpy as np
from scipy import signal


class FMStereoDecoder:
    """400 kHz normalized MPX -> filtered/deemphasized L/R at 400 kHz.

    A small fixed internal cadence makes loop state and the output independent
    of caller chunk boundaries. At most 5 ms of unfinished input is retained.
    Carrier recovery runs at 4 kHz; array filtering remains in native SciPy.
    """
    channels = 2

    def __init__(self, sample_rate=400_000):
        if sample_rate != 400_000:
            raise ValueError("Il decoder stereo richiede MPX a 400 kHz.")
        self.sample_rate = sample_rate
        self.block_size = 2000
        self.control_step = 100
        self.control_rate = sample_rate / self.control_step
        self.pending = np.empty(0, np.float32)
        self.count = 0
        self.pilot_filter = signal.butter(4, 300., fs=sample_rate, output="sos")
        self.pilot_state = np.zeros((len(self.pilot_filter), 2), np.complex128)
        self.phase = 0.
        self.frequency = 0.
        self.alpha = .08
        self.beta = .002
        self.control_history = np.zeros(256, np.complex128)
        self.history_count = 0
        self.good_time = 0.
        self.bad_time = 0.
        self.locked = False
        self.blend_state = np.zeros(1, np.float64)
        self.blend_alpha = math.exp(-1 / (sample_rate * .05))
        self.audio_filter = signal.butter(5, (35., 15_000.), btype="bandpass",
                                          fs=sample_rate, output="sos")
        self.audio_state = np.zeros((len(self.audio_filter), 2, 2), np.float64)
        self.deemphasis_b, self.deemphasis_a = signal.bilinear([1], [50e-6, 1], fs=sample_rate)
        self.deemphasis_state = np.zeros((1, 2), np.float64)
        self.metadata = dict(stereo_locked=False, stereo_blend=0., pilot_snr_db=0.,
                             pilot_frequency_hz=19_000., pilot_amplitude=0.)
        self._within_tick = np.tile(np.arange(100, dtype=np.float64) / 100, self.block_size // 100)
        self._time = np.arange(self.block_size, dtype=np.float64)
        self._window = np.hanning(len(self.control_history))
        self._fft_frequencies = np.fft.fftfreq(len(self.control_history), 1 / self.control_rate)

    def _quality(self, controls):
        self.control_history[:-len(controls)] = self.control_history[len(controls):]
        self.control_history[-len(controls):] = controls
        self.history_count = min(len(self.control_history), self.history_count + len(controls))
        amplitude = 2 * float(np.sqrt(np.mean(abs(self.control_history) ** 2)))
        frequency = self.frequency * self.control_rate / (2 * np.pi)
        if self.history_count < len(self.control_history):
            return False, 0., amplitude
        power = abs(np.fft.fft(self.control_history * self._window)) ** 2
        nearby = abs(self._fft_frequencies - frequency) < 35.
        guard = (abs(self._fft_frequencies) < 220.) & (abs(self._fft_frequencies - frequency) > 55.)
        floor = float(np.mean(power[guard]))
        peak = float(np.max(power[nearby]))
        snr = float(np.clip(10 * np.log10((peak + 1e-18) / (floor + 1e-18)), -60., 100.))
        valid = snr >= 16. and .012 <= amplitude <= .20 and abs(frequency) <= 25.
        return valid, snr, amplitude

    def _block(self, mpx):
        nominal = (self._time + self.count) * (2 * np.pi * 19_000 / self.sample_rate)
        mixed = mpx * np.exp(-1j * nominal)
        pilot, self.pilot_state = signal.sosfilt(self.pilot_filter, mixed, zi=self.pilot_state)
        controls = pilot[::self.control_step]
        phases = np.empty(len(controls), np.float64)
        frequencies = np.empty(len(controls), np.float64)
        for index, value in enumerate(controls):
            self.phase += self.frequency
            error = (math.atan2(value.imag, value.real) - self.phase + np.pi) % (2 * np.pi) - np.pi
            if abs(value) > 1e-5:
                limit = 2 * np.pi * 60 / self.control_rate
                self.frequency = min(limit, max(-limit, self.frequency + self.beta * error))
                self.phase += self.alpha * error
            phases[index] = self.phase
            frequencies[index] = self.frequency
        valid, snr, amplitude = self._quality(controls)
        duration = self.block_size / self.sample_rate
        if valid:
            self.good_time += duration
            self.bad_time = 0.
            if self.good_time >= .08:
                self.locked = True
        else:
            self.good_time = 0.
            self.bad_time += duration
            if self.bad_time >= .025:
                self.locked = False
        # Correct the narrow pilot LPF phase at the tracked frequency. The
        # main sum and regenerated difference then enter identical filters.
        detuning = frequencies * self.control_rate / (2 * np.pi)
        _, response = signal.sosfreqz(self.pilot_filter, worN=2 * np.pi * detuning / self.sample_rate)
        phases -= np.angle(response)
        recovered = nominal + np.repeat(phases, self.control_step) + self._within_tick * np.repeat(frequencies, self.control_step)
        # Analytic extraction of sin(theta) yields theta-pi/2. ITU requires
        # sin(2*theta), hence -sin(2*recovered), including pilot phase offsets.
        subcarrier = -np.sin(2 * recovered)
        target = np.full(len(mpx), 1. if self.locked and valid else 0., np.float64)
        blend, self.blend_state = signal.lfilter([1 - self.blend_alpha], [1, -self.blend_alpha],
                                                target, zi=self.blend_state)
        difference = 2 * mpx * subcarrier * blend
        matrix = np.column_stack((mpx + difference, mpx - difference))
        output, self.audio_state = signal.sosfilt(self.audio_filter, matrix, axis=0, zi=self.audio_state)
        output, self.deemphasis_state = signal.lfilter(self.deemphasis_b, self.deemphasis_a,
                                                      output, axis=0, zi=self.deemphasis_state)
        self.count += len(mpx)
        self.metadata.update(stereo_locked=bool(self.locked and valid), stereo_blend=float(blend[-1]),
                             pilot_snr_db=snr, pilot_frequency_hz=float(19_000 + detuning[-1]),
                             pilot_amplitude=amplitude)
        return output.astype(np.float32)

    def process(self, mpx):
        mpx = np.asarray(mpx, dtype=np.float32)
        if mpx.ndim != 1 or not np.isfinite(mpx).all():
            raise ValueError("MPX stereo non valido.")
        self.pending = np.concatenate((self.pending, mpx))
        ready = len(self.pending) // self.block_size * self.block_size
        output = [self._block(self.pending[start:start + self.block_size])
                  for start in range(0, ready, self.block_size)]
        self.pending = self.pending[ready:].copy()
        return np.concatenate(output) if output else np.empty((0, 2), np.float32)
