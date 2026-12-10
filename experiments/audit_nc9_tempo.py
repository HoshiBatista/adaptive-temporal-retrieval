"""Pinned TEMPO structural/overlap audit; no retrieval or method selection."""

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from audit_nc9_timeqa import EXPECTED

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import build_groups, normalize
from temporalproof.data.tempo import TempoDocument, TempoExample
from temporalproof.evaluation.budget_policy import write_new

MANIFEST = Path("configs/datasets/nc9_tempo_sources_v1.json")
RAW_PLAN = Path("artifacts/research_nc9_20261210/tempo_group_plan.json")
EXPORT = Path("experiments/results/nc9_tempo_audit_v1.json")


def text_hash(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def projected_row(index, query, passage_hashes):
    # Existing grouping compares only query text and normalized passage identity.
    return SimpleNamespace(
        index=index, query_ko=query, docs_ko=[SimpleNamespace(text=h) for h in passage_hashes]
    )


def main():
    import pyarrow.parquet as pq

    manifest = json.loads(MANIFEST.read_text())
    root = Path("data/raw/tempo") / manifest["revision"]
    for item in manifest["files"]:
        path = root / item["path"]
        if path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
            raise ValueError("pinned TEMPO file mismatch")
    rows, identities = [], []

    def add(domain, identifier, query, hashes, prior):
        index = len(rows)
        rows.append(projected_row(index, query, hashes))
        identities.append(
            {"index": index, "domain": domain, "query_id": identifier, "prior_exposure": prior}
        )

    for record in load_archive_records(DEFAULT_ARCHIVE):
        add(
            "company",
            str(record.index),
            record.query_ko,
            [text_hash(d.text) for d in record.docs_ko],
            True,
        )
    tq = Path("artifacts/research_nc9_20261210/timeqa_human_annotated_train.json")
    if sha256_file(tq) != EXPECTED:
        raise ValueError("prior TimeQA audit source drift")
    articles = sorted(
        json.loads(tq.read_text()), key=lambda r: hashlib.sha256(r["index"].encode()).digest()
    )[:40]
    for a in articles:
        for i, (query, anns) in enumerate(a["questions"]):
            add(
                "timeqa_audit",
                f"{a['index']}:{i}",
                query,
                [text_hash(a["paras"][x["para"]]) for x in anns],
                True,
            )
    domain_stats = {}
    expected_counts = {
        "iota": (10372, 10),
        "law": (43288, 35),
        "history": (356493, 801),
        "hsm": (213818, 150),
        "politics": (183394, 150),
    }
    for domain in ("iota", "law", *manifest["domains"]):
        examples = [
            TempoExample.model_validate(r)
            for r in pq.read_table(root / f"examples/{domain}.parquet").to_pylist()
        ]
        if len({e.id for e in examples}) != len(examples):
            raise ValueError("duplicate query ID")
        positive = {d for e in examples for d in e.gold_ids}
        negative = {d for e in examples for d in e.negative_ids} - {"N/A"}
        ids, positive_hashes = set(), {}
        sizes = []
        doc_path = root / f"documents/{domain}.parquet"
        schema = pq.read_schema(doc_path).names
        for batch in pq.ParquetFile(doc_path).iter_batches(batch_size=8192):
            for raw in batch.to_pylist():
                doc = TempoDocument.model_validate(raw)
                if doc.id in ids:
                    raise ValueError("duplicate document ID")
                ids.add(doc.id)
                if doc.id in positive:
                    positive_hashes[doc.id] = text_hash(doc.content)
                if len(sizes) < 40:
                    sizes.append(len(doc.content))
        if (len(ids), len(examples)) != expected_counts[domain]:
            raise ValueError("metadata/observed counts differ")
        if not (positive | negative) <= ids:
            raise ValueError("judgment ID absent from corpus")
        steps = pq.read_table(root / f"steps/{domain}.parquet").to_pylist()
        if len(steps) != len(examples) or {s["id"] for s in steps} != {e.id for e in examples}:
            raise ValueError("step-parent coverage mismatch")
        for e in examples:
            add(
                domain,
                e.id,
                e.query,
                [positive_hashes[d] for d in e.gold_ids],
                domain in ("iota", "law"),
            )
        domain_stats[domain] = {
            "documents": len(ids),
            "queries": len(examples),
            "step_parent_rows": len(steps),
            "document_schema": schema,
            "native_valid_time_fields": False,
            "qrel_cardinality_histogram": dict(Counter(len(e.gold_ids) for e in examples)),
            "sample40_document_lengths": {"min": min(sizes), "max": max(sizes)},
            "gold_and_negative_ids_resolve": True,
        }
        print(domain, len(ids), len(examples), "schema and IDs verified", flush=True)
    groups, audit = build_groups(rows)
    group_for = {q: f"group{min(g)}" for g in groups for q in g}
    contaminated = {group_for[r["index"]] for r in identities if r["prior_exposure"]}
    external = [
        r | {"group": group_for[r["index"]], "eligible": group_for[r["index"]] not in contaminated}
        for r in identities
        if not r["prior_exposure"]
    ]
    write_new(RAW_PLAN, {"queries": external, "grouping_audit": audit})
    eligible = [r for r in external if r["eligible"]]
    write_new(
        EXPORT,
        {
            "stage": "NC9_TEMPO_STRUCTURAL_OVERLAP_AUDIT",
            "utc": datetime.now(UTC).isoformat(),
            "manifest_sha256": sha256_file(MANIFEST),
            "access_protocol_sha256": sha256_file(Path("docs/nc9_external_plan.md")),
            "domains": domain_stats,
            "grouping_audit": audit,
            "external_queries": len(external),
            "eligible_queries": len(eligible),
            "eligible_groups": len({r["group"] for r in eligible}),
            "external_queries_in_prior_components": len(external) - len(eligible),
            "raw_group_plan_sha256": sha256_file(RAW_PLAN),
            "source_files": manifest["files"],
            "new_retrieval_inference": False,
            "independence_scope": (
                "exact/template/char3>=.90/shared-positive identity only; not semantic proof"
            ),
            "query_and_label_access": "structural/overlap audit; no model selection by outcomes",
        },
    )


if __name__ == "__main__":
    main()
