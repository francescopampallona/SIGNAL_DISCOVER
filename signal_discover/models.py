from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class ScanConfig:
    start_mhz: float = 1
    end_mhz: float = 6000
    bin_width_hz: int = 100_000
    sweeps: int = 3
    threshold_db: float = 10.0
    min_hits: int = 1
    lna_gain: int = 16
    vga_gain: int = 20
    tools_dir: str = ""
    serial: str = ""
    demo: bool = False

    def validate(self) -> None:
        if (not np.isfinite(self.start_mhz) or not np.isfinite(self.end_mhz)
                or not 1 <= self.start_mhz < self.end_mhz <= 6000):
            raise ValueError("Intervallo richiesto: 1 ≤ inizio < fine ≤ 6000 MHz.")
        if not 2445 <= self.bin_width_hz <= 5_000_000:
            raise ValueError("Risoluzione FFT consentita: 2445–5000000 Hz.")
        if not 1 <= self.sweeps <= 100 or not 1 <= self.min_hits <= self.sweeps:
            raise ValueError("Passate: 1–100; presenze minime: 1–numero di passate.")
        if not np.isfinite(self.threshold_db) or not 3 <= self.threshold_db <= 60:
            raise ValueError("Soglia sul rumore consentita: 3–60 dB.")
        if self.lna_gain not in range(0, 41, 8) or self.vga_gain not in range(0, 63, 2):
            raise ValueError("Guadagni: LNA 0–40 a passi di 8 dB; VGA 0–62 a passi di 2 dB.")


@dataclass
class Candidate:
    frequency_hz: float
    bandwidth_hz: float
    power_db: float
    noise_db: float
    snr_db: float
    hits: int = 1
    first_seen: str = ""
    last_seen: str = ""


@dataclass
class ScanResult:
    frequencies_hz: np.ndarray
    powers_db: np.ndarray
    signals: List[Candidate]
    completed_sweeps: int
    total_sweeps: int
    demo: bool = False


@dataclass
class ScanUpdate:
    progress: float
    message: str
    result: Optional[ScanResult] = None


@dataclass
class CaptureConfig:
    frequency_hz: float
    sample_rate: int = 8_000_000
    duration_s: float = 0.25
    lna_gain: int = 16
    vga_gain: int = 20
    tools_dir: str = ""
    serial: str = ""
    demo: bool = False
    bandwidth_hint_hz: float = 100_000.0

    def validate(self) -> None:
        if not np.isfinite(self.frequency_hz) or not 1e6 <= self.frequency_hz <= 6e9:
            raise ValueError("La frequenza deve essere compresa tra 1 MHz e 6000 MHz.")
        if self.sample_rate not in (8_000_000, 10_000_000, 12_500_000, 16_000_000, 20_000_000):
            raise ValueError("Sample rate consentiti: 8, 10, 12.5, 16, 20 MS/s.")
        if not np.isfinite(self.duration_s) or not 0.05 <= self.duration_s <= 2:
            raise ValueError("Durata acquisizione consentita: 0.05–2 secondi.")
        if not np.isfinite(self.bandwidth_hint_hz) or self.bandwidth_hint_hz <= 0:
            raise ValueError("La larghezza di banda indicativa deve essere positiva.")
        if self.lna_gain not in range(0, 41, 8) or self.vga_gain not in range(0, 63, 2):
            raise ValueError("Guadagni LNA/VGA non validi.")


@dataclass
class Capture:
    samples: np.ndarray
    sample_rate: int
    center_hz: float
    requested_hz: float
    demo: bool = False
    notes: List[str] = field(default_factory=list)
