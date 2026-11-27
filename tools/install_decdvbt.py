"""Install the pinned Windows receiver CLI locally, without changing USB drivers."""
import hashlib
import io
import json
import os
from pathlib import Path
import urllib.request
import zipfile

VERSION = "0.5.2"
URL = f"https://github.com/CasualArclamp/DecDVB-T/releases/download/v{VERSION}/DecDVB-T-v{VERSION}-windows-x64.zip"
SHA256 = "08b1d9685ad1c3ccbb3ed2ca71a265c6b267cbcd89348c9eaa3bbb42eba6c8e1"
FILES = ("decdvbt.exe", "LICENSE", "README.md")


def install():
    if os.name != "nt":
        raise SystemExit("Questo pacchetto richiede Windows x64.")
    destination = Path(__file__).resolve().parent / "decdvbt"
    destination.mkdir(exist_ok=True)
    print(f"Installazione DecDVB-T {VERSION} (ricevitore DVB-T/T2)", flush=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "SignalDiscover/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = response.read(20_000_001)
    if len(archive) > 20_000_000 or hashlib.sha256(archive).hexdigest() != SHA256:
        raise RuntimeError("Dimensione o SHA256 del decoder non validi.")
    hashes = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as container:
        for filename in FILES:
            candidates = [entry for entry in container.infolist()
                          if entry.filename.replace("\\", "/").split("/")[-1] == filename]
            if len(candidates) != 1 or candidates[0].file_size > 20_000_000:
                raise RuntimeError("Contenuto inatteso nel pacchetto del ricevitore.")
            data = container.read(candidates[0])
            # A fixed flat allowlist prevents archive paths escaping the folder.
            target = destination / filename
            if not target.is_file() or hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(data).digest():
                target.write_bytes(data)
            hashes[filename] = hashlib.sha256(data).hexdigest()
    (destination / "installed.json").write_text(json.dumps(
        {"version": VERSION, "url": URL, "sha256": SHA256, "files_sha256": hashes},
        indent=2) + "\n", encoding="utf-8")
    print(f"Decoder installato in {destination}")


if __name__ == "__main__":
    install()
