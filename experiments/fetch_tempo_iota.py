"""Verify pinned TEMPO Iota inputs; download only with an explicit flag."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

MANIFEST = Path("experiments/configs/m4_tempo_iota_sources_v1.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    total = 0
    for entry in manifest["files"]:
        path = Path(entry["path"])
        path.resolve().relative_to(Path("data/raw/tempo").resolve())
        if urlparse(entry["url"]).hostname not in {"huggingface.co", "raw.githubusercontent.com"}:
            raise ValueError("unexpected source host")
        if not path.exists():
            if not args.download:
                raise ValueError("missing pinned input; rerun with --download")
            with urllib.request.urlopen(entry["url"], timeout=90) as response:
                body = response.read(entry["size"] + 1)
            if len(body) != entry["size"] or hashlib.sha256(body).hexdigest() != entry["sha256"]:
                raise ValueError("download checksum/size mismatch")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(body)
        if (
            path.stat().st_size != entry["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]
        ):
            raise ValueError("existing input differs; refusing overwrite")
        total += entry["size"]
    print(f"Verified {len(manifest['files'])} pinned files, {total} bytes; raw inputs stay local.")


if __name__ == "__main__":
    main()
