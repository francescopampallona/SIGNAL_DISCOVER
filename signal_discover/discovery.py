"""Sequential spectrum survey and automatic IQ classification.

The radio is always owned by one operation at a time. Only analyses assigned a
specific modulation family become visible records; their small plotting arrays
are retained so opening a detail never needs a second acquisition. Raw IQ is
released as soon as each candidate has been analyzed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import threading
from typing import Callable, List, Optional

import numpy as np

from . import backend
from .analysis import AnalysisResult, analyze
from .models import Candidate, CaptureConfig, ScanConfig, ScanResult, ScanUpdate


_FAMILIES = {
    "Portante / CW possibile": "CW",
    "AM possibile": "AM",
    "ASK / OOK possibile": "ASK / OOK",
    "FM / modulazione angolare possibile": "FM",
    "FSK a due livelli possibile": "FSK",
    "PSK possibile": "PSK",
}


def modulation_family(analysis: AnalysisResult) -> Optional[str]:
    """Return a family only for explicit classifier labels.

    This does not upgrade the classifier's qualitative confidence. Unknown
    labels, including the generic QAM/OFDM mixture hypothesis, stay excluded.
    """
    return _FAMILIES.get(analysis.modulation.strip())


def _cache_analysis(analysis: AnalysisResult) -> AnalysisResult:
    """Detach plotted slices from potentially multi-million-sample backing arrays."""
    arrays = ("spectrum_frequencies_hz", "spectrum_db", "constellation", "time_s",
              "envelope", "instantaneous_frequency_hz")
    return replace(analysis, **{name: getattr(analysis, name).copy() for name in arrays},
                   alternatives=list(analysis.alternatives), notes=list(analysis.notes),
                   metrics=dict(analysis.metrics))


@dataclass
class ClassifiedSignal:
    candidate: Candidate
    analysis: AnalysisResult
    capture_config: CaptureConfig
    analyzed_at: str

    @property
    def modulation_family(self) -> str:
        return modulation_family(self.analysis) or ""


@dataclass
class DiscoveryResult:
    scan: ScanResult
    signals: List[ClassifiedSignal] = field(default_factory=list)
    attempted: int = 0
    total_candidates: int = 0
    rejected: int = 0
    errors: List[str] = field(default_factory=list)
    cancelled: bool = False
    error: Optional[str] = None


@dataclass
class DiscoveryUpdate:
    progress: float
    message: str
    scan_result: Optional[ScanResult] = None
    signal: Optional[ClassifiedSignal] = None
    attempted: int = 0
    total_candidates: int = 0
    rejected: int = 0
    error_count: int = 0


def discover(config: ScanConfig, capture_template: CaptureConfig,
             stop: threading.Event,
             on_update: Callable[[DiscoveryUpdate], None]) -> DiscoveryResult:
    """Sweep, then classify candidates in descending SNR order.

    Acquisition settings are snapshotted before the sweep. The template supplies
    duration/sample rate; source, device and gains always match the scan. Fatal
    hardware failures return ``error`` with existing records intact instead of
    retrying every remaining frequency. ``errors`` lists recoverable per-channel
    DSP failures. ``attempted`` includes an acquisition interrupted in flight.
    """
    config = replace(config)
    config.validate()
    template = replace(
        capture_template, frequency_hz=config.start_mhz * 1e6,
        bandwidth_hint_hz=float(config.bin_width_hz),
        lna_gain=config.lna_gain, vga_gain=config.vga_gain,
        tools_dir=config.tools_dir, serial=config.serial, demo=config.demo,
    )
    template.validate()
    result = DiscoveryResult(ScanResult(np.empty(0), np.empty(0), [], 0,
                                       config.sweeps, config.demo))

    def emit(progress: float, message: str, scan_result=None, signal=None) -> None:
        on_update(DiscoveryUpdate(
            progress=float(max(0., min(1., progress))), message=message,
            scan_result=scan_result, signal=signal,
            attempted=result.attempted, total_candidates=result.total_candidates,
            rejected=result.rejected, error_count=len(result.errors),
        ))

    def sweep_update(update: ScanUpdate) -> None:
        if update.result is not None:
            result.scan = update.result
        emit(update.progress * .25, "Scansione · " + update.message,
             scan_result=update.result)

    if stop.is_set():
        result.cancelled = True
        return result
    try:
        result.scan = backend.scan(config, stop, sweep_update)
    except backend.CancelledError:
        result.cancelled = True
        return result
    except (RuntimeError, OSError) as exc:
        result.error = "Scansione non completata: " + str(exc)
        emit(0., result.error)
        return result
    result.total_candidates = len(result.scan.signals)
    emit(.25, f"Scansione terminata · {result.total_candidates} candidati da analizzare",
         scan_result=result.scan)
    if stop.is_set():
        result.cancelled = True
        return result
    if not result.total_candidates:
        emit(1., "Nessuna frequenza candidata sopra la soglia selezionata.")
        return result

    ordered = sorted(result.scan.signals, key=lambda item: item.snr_db, reverse=True)
    for index, candidate in enumerate(ordered):
        if stop.is_set():
            result.cancelled = True
            break
        frequency = candidate.frequency_hz / 1e6
        progress = .25 + .75 * index / result.total_candidates
        emit(progress, f"Analisi automatica {index + 1}/{result.total_candidates} · "
             f"{frequency:.6f} MHz · {len(result.signals)} classificate")
        acquisition = replace(template, frequency_hz=candidate.frequency_hz,
                              bandwidth_hint_hz=candidate.bandwidth_hz)
        result.attempted += 1
        try:
            iq = backend.capture(acquisition, stop)
        except backend.CancelledError:
            result.cancelled = True
            break
        except (RuntimeError, OSError, ValueError) as exc:
            if stop.is_set():
                result.cancelled = True
            else:
                result.error = f"Acquisizione interrotta a {frequency:.6f} MHz: {exc}"
                emit(progress, result.error)
            break
        if stop.is_set():
            del iq
            result.cancelled = True
            break
        accepted = None
        try:
            analysis = analyze(iq, bandwidth_hint_hz=acquisition.bandwidth_hint_hz)
        except ValueError as exc:
            if stop.is_set():
                result.cancelled = True
                break
            result.rejected += 1
            result.errors.append(f"{frequency:.6f} MHz: {exc}")
        except (RuntimeError, OSError) as exc:
            result.error = f"Analisi interrotta a {frequency:.6f} MHz: {exc}"
            emit(progress, result.error)
            break
        else:
            if stop.is_set():
                result.cancelled = True
                break
            if modulation_family(analysis):
                accepted = ClassifiedSignal(
                    candidate=replace(candidate), analysis=_cache_analysis(analysis),
                    capture_config=acquisition,
                    analyzed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
                result.signals.append(accepted)
            else:
                result.rejected += 1
        finally:
            del iq
        progress = .25 + .75 * result.attempted / result.total_candidates
        emit(progress,
             f"Analizzate {result.attempted}/{result.total_candidates} · "
             f"{len(result.signals)} con modulazione · {result.rejected} escluse",
             signal=accepted)

    if stop.is_set():
        result.cancelled = True
    if result.cancelled:
        emit(.25 + .75 * result.attempted / result.total_candidates,
             f"Analisi interrotta · conservate {len(result.signals)} frequenze classificate")
    elif not result.error:
        emit(1., f"Ricerca completata · {len(result.signals)} con modulazione su "
             f"{result.total_candidates} candidati · {result.rejected} escluse")
    return result
