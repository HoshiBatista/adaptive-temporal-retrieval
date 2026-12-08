"""Pinned Law audit/development schema/cue/exact-overlap check, never retrieval evaluation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import normalize
from temporalproof.data.tempo import TempoDocument, TempoExample, load_iota, validate_corpus
from temporalproof.evaluation.english_time_audit import coverage, feature_row


def digest(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def exact_overlap(left, right):
    a, b = Counter(digest(t) for t in left), Counter(digest(t) for t in right)
    shared = set(a) & set(b)
    return {
        "shared_unique_normalized_texts": len(shared),
        "left_rows_matching": sum(a[h] for h in shared),
        "right_rows_matching": sum(b[h] for h in shared),
    }


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = Path("configs/datasets/nc0_tempo_law_audit.json")
    config = json.loads(config_path.read_text())
    root = Path("data/raw/tempo") / config["dataset_revision"]
    for item in config["files"]:
        p = root / item["path"]
        if p.stat().st_size != item["size"] or sha256_file(p) != item["sha256"]:
            raise ValueError("Law pinned source mismatch")
    docs = [
        TempoDocument.model_validate(r)
        for r in pq.read_table(root / "documents/law.parquet").to_pylist()
    ]
    examples = [
        TempoExample.model_validate(r)
        for r in pq.read_table(root / "examples/law.parquet").to_pylist()
    ]
    steps = pq.read_table(root / "steps/law.parquet").to_pylist()
    validate_corpus(docs, examples)
    if len(docs) != 43288 or len(examples) != 35 or len(steps) != 35:
        raise ValueError("metadata/actual row count mismatch")
    if {r["id"] for r in steps} != {e.id for e in examples}:
        raise ValueError("step-parent IDs do not match main examples")
    iota, iq, _ = load_iota()
    company = load_archive_records(DEFAULT_ARCHIVE)
    sample = sorted(docs, key=lambda d: d.id)[:40]
    qfeatures = [feature_row(e.id, e.query) for e in examples]
    dfeatures = [feature_row(d.id, d.content) for d in sample]
    output = {
        "stage": "NC0_LAW_CONTENT_AUDIT",
        "role": "audit_development; no fresh-final-test claim",
        "config_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(Path("docs/nc0_law_content_protocol.md")),
        "dataset_revision": config["dataset_revision"],
        "source_files": config["files"],
        "documents": len(docs),
        "main_queries": len(examples),
        "step_parent_rows": len(steps),
        "gold_count_histogram": dict(Counter(len(e.gold_ids) for e in examples)),
        "published_negative_count_sum": sum(len(e.negative_ids) for e in examples),
        "native_document_columns": pq.read_schema(root / "documents/law.parquet").names,
        "query_sample_cue_coverage": coverage(qfeatures),
        "document_sample_cue_coverage": coverage(dfeatures),
        "query_sample_schema_hash_audit": [
            {
                "id_sha256": hashlib.sha256(e.id.encode()).hexdigest(),
                "query_sha256": hashlib.sha256(e.query.encode()).hexdigest(),
                "characters": len(e.query),
                "gold_count": len(e.gold_ids),
            }
            for e in examples
        ],
        "document_sample_schema_hash_audit": [
            {
                "id_sha256": hashlib.sha256(d.id.encode()).hexdigest(),
                "text_sha256": hashlib.sha256(d.content.encode()).hexdigest(),
                "characters": len(d.content),
            }
            for d in sample
        ],
        "exact_normalized_overlap": {
            "documents_vs_iota": exact_overlap(
                (d.content for d in docs), (d.content for d in iota)
            ),
            "documents_vs_company": exact_overlap(
                (d.content for d in docs), (d.text for r in company for d in r.docs_ko)
            ),
            "queries_vs_iota": exact_overlap((e.query for e in examples), (e.query for e in iq)),
            "queries_vs_company": exact_overlap(
                (e.query for e in examples), (r.query_ko for r in company)
            ),
        },
        "labels_read_for_schema_audit": True,
        "retrieval_outcomes_computed": False,
        "model_inference": False,
        "limits": (
            "exact overlap only; lexical cues are not valid-time accuracy; "
            "independent groups unestablished"
        ),
    }
    with args.output.open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                k: output[k]
                for k in [
                    "documents",
                    "main_queries",
                    "query_sample_cue_coverage",
                    "document_sample_cue_coverage",
                    "exact_normalized_overlap",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
