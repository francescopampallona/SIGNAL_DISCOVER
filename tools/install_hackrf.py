r"""Install pinned conda-forge Windows tools locally; never changes USB drivers.

Usage: .venv\Scripts\python tools/install_hackrf.py
Install-time dependency only: zstandard. Runtime dependencies are the existing
Windows UCRT and Microsoft Visual C++ runtime (14.44.35208 or newer).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import urllib.request
import zipfile

import zstandard


def install() -> None:
    if os.name != "nt":
        raise SystemExit("Questo installer contiene binari Windows x64.")
    base = Path(__file__).resolve().parent
    manifest = json.loads((base / "hackrf-packages.json").read_text(encoding="utf-8"))
    destination = base / "hackrf"
    destination.mkdir(exist_ok=True)
    installed_files = {}
    for package in manifest["packages"]:
        print("Installazione " + package["file"], flush=True)
        request = urllib.request.Request(manifest["channel"] + package["file"],
                                         headers={"User-Agent": "SignalDiscover/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            archive = response.read(25_000_001)
        if len(archive) > 25_000_000:
            raise RuntimeError("Pacchetto oltre il limite previsto.")
        if hashlib.sha256(archive).hexdigest() != package["sha256"]:
            raise RuntimeError("Checksum SHA256 non valido: " + package["file"])
        with zipfile.ZipFile(io.BytesIO(archive)) as container:
            for entry in container.namelist():
                if not entry.endswith(".tar.zst"):
                    continue
                with container.open(entry) as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
                    with tarfile.open(fileobj=stream, mode="r|") as tar:
                        for member in tar:
                            name = PurePosixPath(member.name)
                            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                                continue
                            if name.parts[:2] == ("Library", "bin"):
                                relative = Path(*name.parts)
                            elif name.parts[:2] == ("info", "licenses"):
                                relative = Path("licenses", package["name"], *name.parts[2:])
                            else:
                                continue
                            target = (destination / relative).resolve()
                            if not target.is_relative_to(destination.resolve()):
                                raise RuntimeError("Percorso di estrazione non valido.")
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with tar.extractfile(member) as source, target.open("wb") as output:
                                shutil.copyfileobj(source, output)
                            installed_files[relative.as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
    report = dict(manifest, files_sha256=installed_files,
                  system_dependencies=["Microsoft VC++ runtime >=14.44.35208", "Windows UCRT >=10.0.20348"])
    (destination / "installed.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Strumenti installati in " + str(destination / "Library" / "bin"))


if __name__ == "__main__":
    install()
