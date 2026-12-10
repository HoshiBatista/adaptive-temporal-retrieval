"""Bounded pinned TEMPO download; default is a network-free resource plan."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from temporalproof.data.source import sha256_file

MANIFEST = Path("configs/datasets/nc9_tempo_sources_v1.json")


def checked_item(item, revision):
    path = PurePosixPath(item["path"])
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 2:
        raise ValueError("unsafe source path")
    if path.parts[0] not in ("documents", "examples", "steps") or path.suffix != ".parquet":
        raise ValueError("unexpected source type")
    expected = f"https://huggingface.co/datasets/tempo26/Tempo/resolve/{revision}/{path}"
    if item["url"] != expected or item["size"] <= 0 or len(item["sha256"]) != 64:
        raise ValueError("invalid pinned source")
    return Path(*path.parts)


def fetch(item, revision, root, opener=urlopen):
    path = root / checked_item(item, revision)
    if path.exists():
        if path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
            raise ValueError("existing raw file differs; never overwrite")
        return "reused"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    digest, count = hashlib.sha256(), 0
    request = Request(item["url"], headers={"User-Agent": "TemporalProof-pinned-data-audit"})
    with part.open("xb") as out, opener(request, timeout=60) as response:
        while chunk := response.read(min(1024 * 1024, item["size"] - count + 1)):
            count += len(chunk)
            if count > item["size"]:
                raise ValueError("download exceeded pinned byte limit; partial preserved")
            digest.update(chunk)
            out.write(chunk)
    if count != item["size"] or digest.hexdigest() != item["sha256"]:
        raise ValueError("size/hash mismatch; partial preserved")
    part.rename(path)
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="requires authorized large download")
    parser.add_argument("--domain", action="append", choices=("history", "hsm", "politics"))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    items = [i for i in manifest["files"] if not args.domain or Path(i["path"]).stem in args.domain]
    for item in items:
        checked_item(item, manifest["revision"])
    print(
        json.dumps(
            {
                "files": len(items),
                "bytes": sum(i["size"] for i in items),
                "fetch": args.fetch,
                "query_rows_opened": False,
            }
        )
    )
    if not args.fetch:
        return
    root = Path("data/raw/tempo") / manifest["revision"]
    for item in items:
        print(item["path"], fetch(item, manifest["revision"], root), flush=True)


if __name__ == "__main__":
    main()
