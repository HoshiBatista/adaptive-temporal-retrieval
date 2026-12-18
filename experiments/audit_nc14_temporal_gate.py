"""Bounded real-record ChunQiuTR audit; mixed-prefix exposure is explicitly retained."""

import argparse
import codecs
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from audit_nc13_temporal_data import summarize

from temporalproof.data.source import sha256_file

REVISION = "392d6ec8d62de8256b3b45578f7b4484c22042ce"
BASE = f"https://raw.githubusercontent.com/xbdxwyh/ChunQiuTR/{REVISION}/dataset/"
ROOT = Path("data/raw/nc14_chunqiu_extended_v1")
EXPORT = Path("experiments/results/nc14_temporal_gate_v1.json")
FILES = {
    "time_splits_by_month_v1.json": 100000,
    "queries_all_labeledv3.jsonl": 131072,
    "chunqiu_meta_sid_fixed.json": 1048576,
}


def meta_months(raw):
    text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=False)
    decoder = json.JSONDecoder()
    offset = text.index("{", text.index('"time_mapping"')) + 1
    result = []
    while True:
        try:
            while text[offset].isspace() or text[offset] == ",":
                offset += 1
            if text[offset] == "}":
                break
            _, offset = decoder.raw_decode(text, offset)
            while text[offset].isspace():
                offset += 1
            if text[offset] != ":":
                raise ValueError("invalid time_mapping separator")
            offset += 1
            while text[offset].isspace():
                offset += 1
            month, offset = decoder.raw_decode(text, offset)
            if not isinstance(month, dict):
                raise ValueError("month must be an object")
            result.append(month)
        except (json.JSONDecodeError, IndexError):
            break
    return result


def read_audit():
    split = json.loads((ROOT / "time_splits_by_month_v1.json.received").read_bytes())[
        "split_by_sort_key"
    ]
    raw = (ROOT / "queries_all_labeledv3.jsonl.received").read_bytes()
    queries = [json.loads(line) for line in raw.splitlines(keepends=True) if line.endswith(b"\n")]

    def role(row):
        return split["-".join(map(str, row["sort_key"]))]

    selected = [q for q in queries if role(q) == "train"][:50]
    months = meta_months((ROOT / "chunqiu_meta_sid_fixed.json.received").read_bytes())
    records = []
    for month in months:
        if role(month) != "train":
            continue
        for version in month["versions"]:
            for source, rows in version.items():
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    if isinstance(row, dict) and {"sid", "idx", "text"} <= row.keys():
                        records.append(
                            {"sort_key": month["sort_key"], "source_work": source, **row}
                        )
    records = records[:50]
    if len(selected) != 50 or len(records) != 50:
        raise ValueError("predeclared training sample unavailable")
    query_schema, record_schema = summarize(selected), summarize(records)
    query_schema.pop("nonempty_questions")
    record_schema.pop("nonempty_questions")
    query_schema["nonempty_query_texts"] = sum(bool(q["query"]) for q in selected)
    record_schema["nonempty_evidence_texts"] = sum(bool(r["text"]) for r in records)
    return {
        "revision": REVISION,
        "raw_prefixes": {
            name: {
                "url": BASE + name,
                "received_bytes": (ROOT / f"{name}.received").stat().st_size,
                "sha256": sha256_file(ROOT / f"{name}.received"),
                "hash_scope": "received bytes; query/meta are partial prefixes",
            }
            for name in FILES
        },
        "queries_train50": query_schema,
        "records_train50": record_schema,
        "positive_sid_cardinalities": dict(Counter(str(len(q["pos_sids"])) for q in selected)),
        "train_query_types": dict(Counter(q["type"] for q in selected)),
        "mixed_source_prefix_exposure": {
            "complete_queries_parsed": len(queries),
            "split_counts": dict(Counter(role(q) for q in queries)),
            "query_ids_by_split": {
                name: [q["qid"] for q in queries if role(q) == name]
                for name in sorted({role(q) for q in queries})
            },
            "note": "Mixed train/val/test author file; all parsed IDs are exposed audit data.",
        },
        "complete_meta_months_parsed": len(months),
        "meta_version_value_types": dict(
            Counter(type(v).__name__ for m in months for x in m["versions"] for v in x.values())
        ),
        "official_evaluator_executed": False,
        "native_event_month_supervision_present": True,
        "native_document_valid_time_gate_passed": False,
        "new_benchmark_adopted": False,
        "raw_text_redistributed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        expected = json.loads(EXPORT.read_text())
        if read_audit() != expected["chunqiutr"]:
            raise ValueError("saved audit mismatch")
        print({"training_records_verified": 100, "mixed_prefix_exposure_preserved": True})
        return
    if EXPORT.exists() or not args.download:
        raise ValueError("new audit requires explicit --download and absent export")
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, cap in FILES.items():
        path = ROOT / f"{name}.received"
        if not path.exists():
            request = Request(BASE + name, headers={"Range": f"bytes=0-{cap - 1}"})
            with urlopen(request, timeout=20) as response:
                path.write_bytes(response.read(cap))
        if path.stat().st_size > cap:
            raise ValueError("bounded download exceeded")
    re3 = {"url": "https://api.github.com/repos/cjwyv/Re3", "http_status": None}
    try:
        request = Request(re3["url"], headers={"User-Agent": "TemporalProof-audit"})
        with urlopen(request, timeout=20) as response:
            received = response.read(65536)
            re3.update(
                http_status=response.status, received_sha256=hashlib.sha256(received).hexdigest()
            )
    except HTTPError as exc:
        re3["http_status"] = exc.code
    re3["note"] = "Access result only; a 404 does not establish nonexistence or data suitability."
    result = {
        "scope": "actual train50 queries and train50 evidence records; event time is not validity",
        "chunqiutr": read_audit(),
        "re3_access": re3,
        "document_validity_empirical_experiment": (
            "blocked: no accepted validity/version-chain labels"
        ),
    }
    EXPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print({"training_records_inspected": 100, "re3_http_status": re3["http_status"]})


if __name__ == "__main__":
    main()
