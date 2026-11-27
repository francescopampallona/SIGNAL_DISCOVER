"""Protocol-backed content previews, separate from modulation hypotheses."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import threading
from typing import List, Optional

from . import backend
from .audio_content import AudioPreview, demodulate_audio, fm_baseband
from .discovery import ClassifiedSignal
from .text_content import TextMessage, decode_ax25
from .video_content import VideoPreview, decode_analog_video


@dataclass
class ContentResult:
    frequency_hz: float
    demo: bool = False
    captured_at: str = ""
    duration_s: float = 0.
    audio: Optional[AudioPreview] = None
    messages: List[TextMessage] = field(default_factory=list)
    video: Optional[VideoPreview] = None
    notes: List[str] = field(default_factory=list)
    error: str = ""
    cancelled: bool = False

    @property
    def label(self) -> str:
        if self.cancelled:
            return "Analisi contenuto interrotta"
        if self.error:
            return "Contenuto non disponibile"
        if self.video is not None:
            return "Video analogico · anteprima B/N"
        if self.messages:
            return "Testo AX.25 verificato"
        if self.audio is not None:
            return self.audio.mode
        return "Contenuto non determinabile"

    def summary(self) -> dict:
        result = dict(label=self.label, frequency_hz=self.frequency_hz,
                      source="demo" if self.demo else "hackrf", captured_at=self.captured_at,
                      duration_s=self.duration_s, messages=[asdict(item) for item in self.messages],
                      notes=list(self.notes), error=self.error, cancelled=self.cancelled)
        if self.audio is not None:
            result["audio"] = dict(mode=self.audio.mode, sample_rate=self.audio.sample_rate,
                                   samples=len(self.audio.samples), confidence=self.audio.confidence,
                                   notes=self.audio.notes, evidence=self.audio.evidence)
        if self.video is not None:
            result["video"] = dict(standard=self.video.standard, frames=len(self.video.frames),
                                   frame_rate=self.video.frame_rate, confidence=self.video.confidence,
                                   notes=self.video.notes, evidence=self.video.evidence)
        return result


def _cancelled(result: ContentResult) -> ContentResult:
    """Do not expose media produced while the caller cancelled this request."""
    result.cancelled = True
    result.audio, result.video, result.messages = None, None, []
    return result


def inspect_content(record: ClassifiedSignal, stop: threading.Event) -> ContentResult:
    """Acquire a short fresh preview; recognize only actually supported formats."""
    family = record.modulation_family
    result = ContentResult(record.analysis.frequency_hz, record.capture_config.demo)
    result.notes.append("L’assenza di un formato riconosciuto non dimostra la cifratura.")
    if stop.is_set():
        return _cancelled(result)
    if family not in ("AM", "FM", "FSK"):
        result.notes.append("Per questa modulazione manca un decoder di contenuto compatibile. "
                            "Sono supportati audio AM/FM, AX.25 AFSK1200 e video analogico PAL/NTSC B/N.")
        return result
    bandwidth = max(record.capture_config.bandwidth_hint_hz,
                    record.analysis.occupied_bandwidth_hz, 12_500.)
    if family == "FM" and bandwidth >= 75_000:
        bandwidth = max(bandwidth, 200_000.)
    wide = bandwidth >= 500_000
    config = replace(record.capture_config, frequency_hz=min(6e9, max(1e6, result.frequency_hz)),
                     sample_rate=20_000_000 if wide else 8_000_000,
                     duration_s=.5 if wide else 2., bandwidth_hint_hz=bandwidth)
    try:
        capture = backend.capture(config, stop)
        result.captured_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        result.duration_s = len(capture.samples) / capture.sample_rate
        result.notes.extend(capture.notes)
        if stop.is_set():
            return _cancelled(result)
        if wide and family in ("AM", "FM"):
            result.video = decode_analog_video(capture, family, bandwidth)
        if stop.is_set():
            return _cancelled(result)
        if result.video is None:
            if family in ("FM", "FSK"):
                baseband, rate = fm_baseband(capture, bandwidth, output_rate=48000)
                if stop.is_set():
                    return _cancelled(result)
                result.messages = decode_ax25(baseband, rate)
            if stop.is_set():
                return _cancelled(result)
            if not result.messages:
                result.audio = demodulate_audio(capture, family, bandwidth)
        if stop.is_set():
            return _cancelled(result)
    except backend.CancelledError:
        return _cancelled(result)
    except (OSError, RuntimeError, ValueError) as exc:
        result.error = str(exc)
    if result.audio is not None:
        result.notes.append("L’audio demodulato può contenere voce, musica, toni o rumore: "
                            "la demodulazione non ne certifica il contenuto.")
    if not result.messages and result.video is None:
        result.notes.append("Nessun testo AX.25 valido o sincronismo video analogico verificato. "
                            "Per i dati RDS delle radio FM avvia l’ascolto live. "
                            "DMR, DVB e altri protocolli digitali non sono decodificati.")
    return result
