"""Independent date-provenance signals and bounded verified-TLS source checks."""

import argparse
import json
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from audit_nc14_veritas import PREFIX, ROOT, SHA

from temporalproof.data.source import sha256_file

WORK = Path("artifacts/nc17_date_sources_v1")
EXPORT = Path("experiments/results/nc17_date_provenance_v1.json")


def acquire():
    WORK.mkdir(exist_ok=False)
    old = json.loads(Path("artifacts/nc15_temporal_sources_v1/acquisition.json").read_text())

    def fetch(row):
        value = {k: v for k, v in row.items() if k in ("name", "url", "document_id")}
        try:
            with urlopen(
                Request(row["url"], headers={"User-Agent": "TemporalProof-date-audit"}), timeout=10
            ) as r:
                blob = r.read(1024**2 + 1)
                if len(blob) > 1024**2:
                    raise ValueError("response cap")
                path = WORK / (row["name"] + ".bin")
                path.write_bytes(blob)
                return value | {"status": r.status, "bytes": len(blob), "sha256": sha256_file(path)}
        except URLError as exc:
            return value | {
                "status": getattr(exc, "code", None),
                "reason_type": type(exc.reason).__name__,
                "reason": str(exc.reason)[:200],
            }

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(fetch, old))
    (WORK / "access.json").write_text(json.dumps(result, indent=2) + "\n")


def inspect():
    path = ROOT / "release.tar.gz"
    if sha256_file(path) != SHA:
        raise ValueError("immutable source archive drift")
    with tarfile.open(path, "r:gz") as tar:
        documents = [
            json.loads(line) for line in tar.extractfile(PREFIX + "dataset/documents.jsonl")
        ]
    versions = [d for d in documents if d["metadata"].get("law_gov_version_id")]
    direct = re.compile(
        r"вводится\s+в\s+действие|вступает\s+в\s+силу|қолданысқа\s+енгізіледі|күшіне\s+енеді", re.I
    )
    relative = re.compile(
        r"после\s+(?:дня\s+)?(?:его\s+)?первого\s+официального\s+опубликования|алғашқы\s+ресми\s+жарияланған",
        re.I,
    )
    return {
        "archive_sha256": SHA,
        "version_documents": len(versions),
        "published_date_equals_version_snapshot_date": sum(
            d["published_at"][:10] == d["metadata"]["law_gov_version_date"] for d in versions
        ),
        "documents_containing_effective_clause_signals": sum(
            bool(direct.search(d["content"])) for d in versions
        ),
        "documents_containing_relative_publication_clause_signals": sum(
            bool(relative.search(d["content"])) for d in versions
        ),
        "signals_are_applicability_gold": False,
        "fact_intervals_repaired": False,
        "held_out_qa_gold_read": False,
        "native_validity_gate_closed": False,
        "access": json.loads((WORK / "access.json").read_text()),
        "access_sha256": sha256_file(WORK / "access.json"),
        "warning": (
            "Clause mentions can quote other acts; snapshot, publication and effective dates "
            "cannot be equated automatically."
        ),
        "script_sha256": sha256_file(Path(__file__)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--acquire", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.acquire:
        acquire()
    result = inspect()
    if a.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("date audit replay mismatch")
        print("NC17 date-provenance audit replay passed; native gate still open")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "access"}))


if __name__ == "__main__":
    main()
