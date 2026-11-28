"""Channel search and playback: identities come from decoders, never the plan."""
from dataclasses import replace
import importlib

from .digital_channels import PROFILES
from .digital_detection import inspect_digital, make_demo_capture


def _runtime(family):
    return importlib.import_module(".dab_runtime" if family == "DAB" else ".tv_runtime", __package__)


def search(profile, template, stop, on_update, timeout_s=12):
    if profile not in PROFILES:
        raise ValueError("Profilo di ricerca digitale non valido.")
    channels = PROFILES[profile]
    results = []
    for index, channel in enumerate(channels):
        if stop.is_set():
            break
        family = "DAB" if channel.system == "DAB+" else "DVB"
        config = replace(template, frequency_hz=channel.frequency_hz,
                         bandwidth_hint_hz=channel.bandwidth_hz,
                         sample_rate=8000000 if family == "DAB" else 20000000)
        config.validate()
        row = dict(key=channel.key, channel=channel.channel, frequency_hz=channel.frequency_hz,
                   system=channel.system, family=family, expected=channel.expected,
                   demo=config.demo, name="", confirmed=False, services=[],
                   message="Ricerca in corso…", detail=f"Canale {channel.channel} · {channel.frequency_hz / 1e6:.6f} MHz",
                   progress=index / len(channels), receiver_gains=dict(lna=config.lna_gain, vga=config.vga_gain), attempts=[])

        def update(changes):
            row.update(changes)
            on_update(dict(row))

        update({})
        try:
            if config.demo:
                capture = make_demo_capture(config.frequency_hz, family, sample_rate=config.sample_rate)
                detection = inspect_digital(capture, family)
                result = dict(message="DEMO · OFDM sintetico", confirmed=False,
                              detail=detection["hypothesis"] + ". Nessun programma codificato nella demo.",
                              services=[], detection=detection)
            else:
                result = _runtime(family).probe(config, stop, update, timeout_s=timeout_s)
                attempts = [dict(lna=config.lna_gain, vga=config.vga_gain, confirmed=bool((result or {}).get("confirmed")))]
                # At 16/16, measured RF AC was below one ADC count on this
                # receiver. Retry low-gain failures once, without changing
                # saved settings or overriding an already high user gain.
                if (not stop.is_set() and not (result or {}).get("confirmed")
                        and (result or {}).get("adc_clip_fraction", 0.) <= .005
                        and config.lna_gain < 32 and config.vga_gain < 32):
                    config = replace(config, lna_gain=32, vga_gain=32)
                    update(dict(message="Nessun aggancio · riprovo con LNA/VGA 32/32 dB",
                                receiver_gains=dict(lna=32, vga=32)))
                    result = _runtime(family).probe(config, stop, update, timeout_s=timeout_s)
                    attempts.append(dict(lna=32, vga=32, confirmed=bool((result or {}).get("confirmed"))))
                row["attempts"] = attempts
            if result:
                update(result)
                update(dict(detail=row.get("detail", "") + f"\nGuadagni usati: LNA {config.lna_gain} dB · VGA {config.vga_gain} dB",
                            receiver_gains=dict(lna=config.lna_gain, vga=config.vga_gain)))
        except Exception as exc:
            if not stop.is_set():
                update(dict(message="Errore ricezione", detail=str(exc), error=str(exc)))
        if stop.is_set():
            update(dict(message="Ricerca interrotta"))
        else:
            update(dict(progress=(index + 1) / len(channels)))
        results.append(dict(row))
    return dict(results=results, cancelled=stop.is_set(), total=len(channels))


def receive(result, service, template, stop, on_update, on_frame, volume):
    if result.get("demo"):
        raise ValueError("La demo sintetica non contiene programmi audio/video codificati.")
    # The selector must refer to a service actually returned by this multiplex.
    selected = next((entry for entry in result.get("services", ())
                     if str(entry["id"]) == str(service["id"])), None)
    if not selected:
        raise ValueError("Cerca nuovamente il multiplex per selezionare un programma ricevuto.")
    if selected.get("encrypted"):
        raise ValueError("Il programma segnala accesso condizionato; non è riproducibile da questo ricevitore.")
    family = result["family"]
    gains = result.get("receiver_gains", {})
    config = replace(template, frequency_hz=result["frequency_hz"], demo=False,
                     bandwidth_hint_hz=1536000 if family == "DAB" else 8000000,
                     sample_rate=8000000 if family == "DAB" else 20000000,
                     lna_gain=gains.get("lna", template.lna_gain), vga_gain=gains.get("vga", template.vga_gain))
    config.validate()
    if family == "DAB":
        return _runtime(family).receive(config, selected, stop, on_update, volume=volume)
    from .digital_media import TSPlayer
    with TSPlayer(selected["id"], selected["kind"], on_frame, volume) as player:
        def update(changes):
            stats = player.snapshot()
            if stats["media_error"]:
                raise RuntimeError(stats["media_error"])
            on_update(dict(changes, **stats))
        stats = _runtime(family).play(config, selected["id"], stop, update, player.feed)
        return dict(stats or {}, **player.snapshot())
