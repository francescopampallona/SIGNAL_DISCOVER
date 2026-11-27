"""Broadcast acquisition choices shared by survey and manual detail."""
from dataclasses import replace

from . import backend


def broadcast_band(frequency_hz):
    return 87.5e6 <= frequency_hz <= 108e6


def broadcast_am_band(frequency_hz):
    """Receivable MW portion and the broadcast HF bands offered as presets.

    This selects an analysis/listening profile, never a modulation label.
    HackRF's specified lower bound excludes the MW frequencies below 1 MHz.
    """
    return any(low <= frequency_hz <= high for low, high in (
        (1e6, 1.6065e6), (5.9e6, 6.2e6), (9.4e6, 9.9e6)))


def analysis_capture_config(config):
    # An instantaneous sweep may only see the loud centre of a station. Do not
    # use that narrow threshold crossing as its FM receiver passband.
    if broadcast_band(config.frequency_hz):
        return replace(config, bandwidth_hint_hz=max(200_000., config.bandwidth_hint_hz))
    if broadcast_am_band(config.frequency_hz):
        # A 3-kHz survey bin can contain only the carrier of an AM station.
        # The analyzer measures +/- hint around that carrier: preserve the
        # audio sidebands through 4.5 kHz without including the next 9-kHz
        # MW carrier merely by widening every candidate to a 12-kHz hint.
        return replace(config, bandwidth_hint_hz=max(6_000., config.bandwidth_hint_hz))
    return config


def analyze_with_gain_retry(capture, config, stop, analyzer, on_status=None):
    analysis = analyzer(capture, bandwidth_hint_hz=config.bandwidth_hint_hz)
    metrics = analysis.metrics
    weak_adc = metrics.get("peak_component_fs", 1.) < .12
    if (config.demo or not broadcast_band(config.frequency_hz) or not weak_adc
            or metrics.get("clipped_fraction", 0.) >= .001 or stop.is_set()
            or (config.lna_gain >= 32 and config.vga_gain >= 32)):
        return analysis, config
    retry = replace(config, lna_gain=max(32, config.lna_gain), vga_gain=max(32, config.vga_gain))
    if on_status:
        on_status("Canale FM debole · verifica con LNA %d / VGA %d dB…" % (retry.lna_gain, retry.vga_gain))
    stronger = backend.capture(retry, stop)
    if stop.is_set():
        return analysis, config
    measured = analyzer(stronger, bandwidth_hint_hz=retry.bandwidth_hint_hz)
    del stronger
    # Keep the retry only if it improves evidence without appreciable clipping.
    if (measured.metrics.get("clipped_fraction", 0.) < .001
            and (measured.snr_db > analysis.snr_db + 1.
                 or measured.modulation.startswith("FM broadcast"))):
        measured.notes.append("Seconda acquisizione FM con LNA %d / VGA %d dB: "
                              "le impostazioni globali restano quelle scelte dall’utente." %
                              (retry.lna_gain, retry.vga_gain))
        return measured, retry
    return analysis, config
