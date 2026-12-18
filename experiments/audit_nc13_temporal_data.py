"""Explicit size-bounded prefix acquisition and fifty-record temporal schema audit."""

import argparse
import codecs
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

LIMIT = 2 * 1024 * 1024
SOURCES = {
    "tempreason_train_l2": {
        "url": "https://huggingface.co/datasets/tonytan48/TempReason/resolve/"
        "1646dea364ac667dd6098646da7d6638de00cc71/train_l2.json",
        "revision": "1646dea364ac667dd6098646da7d6638de00cc71",
        "role": "author training L2 only; no dev/test acquisition",
    },
    "chronoqa_development_audit": {
        "url": "https://raw.githubusercontent.com/czy1999/ChronoQA/"
        "dba13ba1d39a2307cfb6b0b8ba1b723860c07c87/chronoqa.json",
        "revision": "dba13ba1d39a2307cfb6b0b8ba1b723860c07c87",
        "role": "first50 of author unsplit pool, explicitly exposed development audit",
    },
}
RAW = Path("data/raw/nc13_temporal_audit_v1")
EXPORT = Path("experiments/results/nc13_temporal_data_audit_v1.json")


def prefix_records(raw: bytes, count=50):
    text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=False)
    decoder = json.JSONDecoder()
    offset = len(text) - len(text.lstrip())
    array = text[offset : offset + 1] == "["
    offset += int(array)
    records = []
    while len(records) < count:
        while offset < len(text) and (text[offset].isspace() or (array and text[offset] == ",")):
            offset += 1
        if offset == len(text) or (array and text[offset] == "]"):
            return None
        try:
            value, offset = decoder.raw_decode(text, offset)
        except json.JSONDecodeError:
            return None
        if not isinstance(value, dict):
            raise ValueError("sample record must be an object")
        records.append(value)
    return records


def acquire(name, specification):
    raw_path = RAW / f"{name}.prefix"
    meta_path = RAW / f"{name}.acquisition.json"
    if raw_path.exists():
        raw = raw_path.read_bytes()
        meta = json.loads(meta_path.read_text())
        if hashlib.sha256(raw).hexdigest() != meta["received_prefix_sha256"]:
            raise ValueError("saved prefix drift")
        return prefix_records(raw), meta
    request = Request(specification["url"], headers={"Range": f"bytes=0-{LIMIT - 1}"})
    chunks = bytearray()
    started = time.monotonic()
    with urlopen(request, timeout=20) as response:
        while len(chunks) < LIMIT and time.monotonic() - started < 60:
            part = response.read(min(16384, LIMIT - len(chunks)))
            if not part:
                break
            chunks.extend(part)
            rows = prefix_records(bytes(chunks))
            if rows is not None:
                break
        meta = {
            **specification,
            "http_status": response.status,
            "content_range": response.headers.get("Content-Range"),
            "received_bytes": len(chunks),
            "received_prefix_sha256": hashlib.sha256(chunks).hexdigest(),
            "hash_scope": "received prefix only; not a full-file hash",
            "full_file_acquired": False,
        }
    if prefix_records(bytes(chunks)) is None:
        raise ValueError("fifty complete records unavailable within bounded prefix")
    raw_path.write_bytes(chunks)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return prefix_records(bytes(chunks)), meta


def summarize(rows):
    schemas = Counter(tuple(sorted(row)) for row in rows)
    types = defaultdict(Counter)
    nested = defaultdict(Counter)
    for row in rows:
        for key, value in row.items():
            types[key][type(value).__name__] += 1
            if isinstance(value, dict):
                for subkey, item in value.items():
                    nested[f"{key}.{subkey}"][type(item).__name__] += 1
    temporal = {
        "valid_from",
        "valid_until",
        "validity",
        "start_time",
        "end_time",
        "t_s",
        "t_e",
        "publication_date",
        "ingestion_date",
        "question_date",
        "date",
        "from",
        "end",
    }
    return {
        "records_inspected": len(rows),
        "schemas": [{"fields": list(keys), "count": n} for keys, n in schemas.items()],
        "field_types": {key: dict(value) for key, value in types.items()},
        "nested_field_types": {key: dict(value) for key, value in nested.items()},
        "top_level_temporal_named_fields": sorted(temporal & set(types)),
        "nonempty_questions": sum(bool(row.get("question")) for row in rows),
        "semantic_validity_requires_review": True,
    }


def main(download):
    if EXPORT.exists():
        raise ValueError("audit export exists; preserve recorded audit")
    if not download:
        raise ValueError("explicit --download required for bounded public prefixes")
    RAW.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, specification in SOURCES.items():
        rows, provenance = acquire(name, specification)
        if rows is None or len(rows) != 50:
            raise ValueError("sample coverage mismatch")
        (RAW / f"{name}.first50.derived.json").write_text(json.dumps(rows, ensure_ascii=False))
        outputs[name] = {"provenance": provenance, "audit": summarize(rows)}
    EXPORT.write_text(
        json.dumps(
            {
                "scope": "actual fifty-record schema audit, no model inference or test-file access",
                "datasets": outputs,
                "raw_text_redistributed": False,
                "new_benchmark_adopted": False,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({name: value["audit"]["schemas"] for name, value in outputs.items()}))


def verify_saved():
    saved = json.loads(EXPORT.read_text())
    for name, entry in saved["datasets"].items():
        raw = (RAW / f"{name}.prefix").read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["provenance"]["received_prefix_sha256"]:
            raise ValueError("prefix hash mismatch")
        if summarize(prefix_records(raw)) != entry["audit"]:
            raise ValueError("schema replay mismatch")
    return {"datasets_verified": len(saved["datasets"]), "records_verified": 100}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(verify_saved()) if args.verify else main(args.download)
