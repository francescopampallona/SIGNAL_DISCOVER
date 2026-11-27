"""Install pinned official digital receiver binaries in this project only.

No driver installation, registry edits, firmware updates or installer execution.
Windows welle-cli was discontinued after 2.2, so that last CLI is deliberately
pinned. Its original Qt installer contains ordinary CRC-protected 7z archives.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import struct
import subprocess
from urllib.request import urlopen
import zlib

ROOT = Path(__file__).resolve().parent.parent
WELLE_URL = "https://github.com/AlbrechtL/welle.io/releases/download/v2.2/welle.io_2.2_Windows_Setup.exe"
WELLE_SHA256 = "8206a69a31fe7634fbbdc38b2a3e07d3baf210331caed041bd662549b0456a60"


def download(url, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        partial = target.with_suffix(target.suffix + ".partial")
        with urlopen(url, timeout=60) as source, partial.open("wb") as output:
            shutil.copyfileobj(source, output)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Checksum diverso da quello previsto: download non utilizzato.")
        partial.replace(target)
    return target


def sevenzip():
    candidates = [shutil.which("7z"), "C:/Program Files/7-Zip/7z.exe", "C:/Program Files (x86)/7-Zip/7z.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("7-Zip non trovato. Installare 7-Zip e ripetere questo comando.")


def install_dab():
    directory = ROOT / "tools/welle"
    archive = download(WELLE_URL, directory / "welle.io_2.2_Windows_Setup.exe", WELLE_SHA256)
    data = archive.read_bytes()
    index, count = 0, 0
    archives = directory / "archives"
    archives.mkdir(exist_ok=True)
    while True:
        index = data.find(b"7z\xbc\xaf\x27\x1c", index)
        if index < 0:
            break
        if index + 32 <= len(data) and zlib.crc32(data[index + 12:index + 32]) == struct.unpack_from("<I", data, index + 8)[0]:
            offset, size = struct.unpack_from("<QQ", data, index + 12)
            end = index + 32 + offset + size
            if end <= len(data):
                component = archives / f"{count:02}.7z"
                component.write_bytes(data[index:end])
                listing = subprocess.run([sevenzip(), "l", str(component)], capture_output=True, text=True, check=True).stdout
                if "welle-cli.exe" in listing:
                    subprocess.run([sevenzip(), "x", str(component), "-o" + str(directory / "runtime"), "-y", "-bso0"], check=True)
                count += 1
        index += 6
    if not (directory / "runtime/welle-cli.exe").is_file():
        raise RuntimeError("welle-cli.exe non trovato nell'archivio ufficiale.")
    for filename, checksum in (("COPYING", "cc2e4f3d82cca92a4a196a811c02f0b4814467bb8dc42f72d083df552db59a6e"),
                               ("AUTHORS", "76adceb112901744b37fd89e41f75bc0079390b23f250926c2f38edfc4a741cb")):
        download("https://raw.githubusercontent.com/AlbrechtL/welle.io/v2.2/" + filename,
                 directory / filename, checksum)
    manifest = dict(name="welle-cli", version="2.2", url=WELLE_URL, sha256=WELLE_SHA256,
                    source="https://github.com/AlbrechtL/welle.io/tree/v2.2", license="GPL-2.0-or-later",
                    method="Original Qt installer: embedded 7z extraction only; installer never executed")
    (directory / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Decoder DAB installato:", directory / "runtime/welle-cli.exe")


def install_tv():
    try:
        from .install_decdvbt import install
    except ImportError:
        from install_decdvbt import install
    install()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dab", action="store_true")
    parser.add_argument("--tv", action="store_true")
    args = parser.parse_args()
    if args.dab or not args.tv:
        install_dab()
    if args.tv or not args.dab:
        install_tv()
