"""Finite receive-only IQ measurements with the official libhackrf tools."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_discover import backend
from signal_discover.digital_detection import inspect_digital
from signal_discover.models import Capture
from signal_discover.settings import load_settings


def measure(frequency, family, lna, vga, amp, seconds, directory, settings, offset_mhz=None):
    rate = 20000000 if family == "TV" else 8000000
    offset = 1000000 if family == "TV" else 2000000
    if offset_mhz is not None:
        offset = round(offset_mhz * 1e6)
    center = int(frequency + offset)
    bandwidth = 8000000 if family == "TV" else 1536000 if family == "DAB" else 200000
    path = directory / f"{frequency / 1e6:.6f}_{lna}_{vga}_amp{amp}.cs8"
    command = [backend.find_tool("hackrf_transfer", settings["tools_dir"]), "-r", str(path),
               "-f", str(center), "-s", str(rate), "-b", "15000000" if family == "TV" else "6000000",
               "-n", str(int(rate * seconds)), "-l", str(lna), "-g", str(vga), "-a", str(amp), "-p", "0"]
    if settings["serial"]:
        command += ["-d", settings["serial"]]
    start = time.monotonic()
    process = subprocess.run(command, capture_output=True, timeout=seconds + 12, **backend._process_options())
    if process.returncode:
        raise RuntimeError(process.stderr.decode("utf-8", "replace"))
    raw = np.memmap(path, dtype=np.int8, mode="r").reshape(-1, 2)
    # Discard tuner startup only for metrics; preserve every original byte.
    skip = min(int(rate * .08), len(raw) // 4)
    steady = raw[skip:skip + min(4_000_000, int(rate * .35))]
    x = (steady[:, 0].astype(np.float32) + 1j * steady[:, 1].astype(np.float32)) / 128
    ac = x - x.mean()
    f, p = signal.welch(x[:1048576], fs=rate, nperseg=16384, noverlap=8192,
                        return_onesided=False, detrend=False, scaling="spectrum")
    f, p = np.fft.fftshift(f) + center, np.fft.fftshift(p)
    selected = np.abs(f - frequency) < bandwidth / 2
    outside = (np.abs(f - frequency) > bandwidth / 2 + 150000) & (np.abs(f - frequency) < bandwidth / 2 + 500000)
    metrics = dict(frequency_hz=frequency, family=family, sample_rate=rate, center_hz=center,
        lna=lna, vga=vga, rf_amp=amp, source="hackrf", created_at=datetime.now(timezone.utc).isoformat(),
        duration_s=len(raw) / rate, wall_s=time.monotonic() - start, raw_path=str(path.resolve()),
        mean_i=float(steady[:, 0].mean()), mean_q=float(steady[:, 1].mean()),
        rms_ac_counts=float(np.sqrt(np.mean(abs(ac) ** 2)) * 128),
        rms_ac_dbfs=float(10 * np.log10(np.mean(abs(ac) ** 2) + 1e-30)),
        clip_fraction=float(np.mean(np.abs(steady.astype(np.int16)) >= 126)),
        component_p99=float(np.percentile(np.abs(steady.astype(np.int16)), 99)),
        median_channel_to_adjacent_db=float(10 * np.log10(np.median(p[selected]) / (np.median(p[outside]) + 1e-30))),
        median_channel_db=float(10 * np.log10(np.median(p[selected]) + 1e-30)),
        command=command, stderr=process.stderr.decode("utf-8", "replace")[-2500:])
    if family in ("DAB", "TV"):
        metrics["waveform"] = inspect_digital(Capture(x, rate, center, frequency), "DVB" if family == "TV" else "DAB")
    np.savez_compressed(path.with_suffix(".npz"), frequencies=f, power=p)
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequencies", type=float, nargs="+")
    parser.add_argument("--family", choices=("FM", "DAB", "TV"), default="DAB")
    parser.add_argument("--gains", nargs="+", default=["16:16", "32:32", "40:40"])
    parser.add_argument("--amp", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seconds", type=float, default=.4)
    parser.add_argument("--offset-mhz", type=float)
    args = parser.parse_args()
    if not .2 <= args.seconds <= 10:
        parser.error("Durata consentita 0.2–10 s")
    settings, warning = load_settings()
    if warning:
        raise RuntimeError(warning)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(f * 1e6, args.family) for f in args.frequencies] if args.frequencies else [
        (98.7e6, "FM"), (192352000, "DAB"), (222064000, "DAB"), (602e6, "TV"), (626e6, "TV")]
    results = []
    for frequency, family in jobs:
        for gains in args.gains:
            lna, vga = map(int, gains.split(":"))
            if lna not in range(0, 41, 8) or vga not in range(0, 63, 2):
                raise ValueError("Guadagno non valido")
            try:
                result = measure(frequency, family, lna, vga, args.amp, args.seconds, args.output, settings, args.offset_mhz)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                result = dict(frequency_hz=frequency, family=family, lna=lna, vga=vga, rf_amp=args.amp, error=str(exc))
            results.append(result)
            if result.get("error"):
                print(f"{frequency / 1e6:.6f} {lna}/{vga}: {result['error'][-500:]}", flush=True)
            else:
                print(f"{frequency / 1e6:.6f} {lna}/{vga} amp{args.amp}: RMS={result['rms_ac_counts']:.2f}counts clip={result['clip_fraction']:.3%} delta={result['median_channel_to_adjacent_db']:.2f}dB OFDM={result.get('waveform', {}).get('detected')}", flush=True)
            (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            time.sleep(.3)


if __name__ == "__main__":
    main()
