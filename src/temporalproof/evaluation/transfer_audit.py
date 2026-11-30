"""T0: metadata-only audit of the reserved TimelyRAG transfer domains.

Reports schema, M0-style integrity statistics and overlap with the Company Policies
development domain. No retrieval model, ranking or metric is computed, and no text is
written to the report.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.audit import audit_records
from temporalproof.data.domains import (
    TRANSFER_DOMAINS,
    load_domain_records,
    load_domain_records_with_report,
    raw_schema,
)
from temporalproof.data.source import ARCHIVE_SHA256, DEFAULT_ARCHIVE, REVISION, sha256_file
from temporalproof.data.splits import normalize
from temporalproof.data.timelyqa import DatasetError, QueryRecord
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams, jaccard

STAGE = "T0"
SEED = 1729
NEAR_SAMPLE = 200
THRESHOLDS = (0.5, 0.7, 0.9)


def hangul_share(texts: Sequence[str]) -> float:
    return float(np.mean([any("가" <= c <= "힣" for c in t) for t in texts]))


def sample_ids(ids: Sequence[int], tag: str, size: int) -> list[int]:
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{SEED}:{tag}:{i}".encode()).digest(), i))[
        :size
    ]


def max_similarities(queries: Sequence[frozenset], pool: Sequence[frozenset]) -> list[float]:
    return [max(jaccard(q, p) for p in pool) for q in queries]


def similarity_summary(values: Sequence[float]) -> dict:
    array = np.asarray(values)
    return {
        "sampled": len(array),
        "median": float(np.median(array)),
        **{f"at_least_{t}": int((array >= t).sum()) for t in THRESHOLDS},
    }


def overlap(records: Sequence[QueryRecord], reference: Sequence[QueryRecord], tag: str) -> dict:
    """Exact normalized-text overlap plus sampled near-duplicate similarity."""
    docs = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    ref_docs = [d.text for r in reference for d in r.docs_ko]
    ref_doc_keys = {normalize(t) for t in ref_docs}
    ref_query_keys = {normalize(r.query_ko) for r in reference}
    doc_keys = {i: normalize(t) for i, t in docs.items()}
    exact_docs = sum(k in ref_doc_keys for k in doc_keys.values())
    exact_queries = sum(normalize(r.query_ko) in ref_query_keys for r in records)
    ref_doc_grams = [char_trigrams(t) for t in ref_docs]
    ref_query_grams = [char_trigrams(r.query_ko) for r in reference]
    doc_sample = sample_ids(list(docs), f"{tag}:doc", NEAR_SAMPLE)
    query_sample = sample_ids([r.index for r in records], f"{tag}:query", NEAR_SAMPLE)
    by_id = {r.index: r for r in records}
    return {
        "exact_document_text_matches": exact_docs,
        "document_count": len(docs),
        "exact_query_text_matches": exact_queries,
        "query_count": len(records),
        "sampled_document_max_jaccard": similarity_summary(
            max_similarities([char_trigrams(docs[i]) for i in doc_sample], ref_doc_grams)
        ),
        "sampled_query_max_jaccard": similarity_summary(
            max_similarities(
                [char_trigrams(by_id[i].query_ko) for i in query_sample], ref_query_grams
            )
        ),
        "doc_id_range": [min(docs), max(docs)],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    args = parser.parse_args(argv)
    company = load_domain_records(args.archive, "company_policies")
    company_doc_ids = {d.global_doc_id for r in company for d in r.docs_ko}
    domains: dict[str, dict] = {}
    loaded: dict[str, list[QueryRecord]] = {}
    for domain in TRANSFER_DOMAINS:
        report: dict = {"raw_schema": raw_schema(args.archive, domain)}
        try:
            records, adapter_report = load_domain_records_with_report(args.archive, domain)
        except (DatasetError, ValueError) as error:
            report["strict_adapter"] = {"accepted": False, "error": type(error).__name__}
            domains[domain] = report
            continue
        loaded[domain] = records
        audit = audit_records(records)
        audit["query_grouping"].pop("groups")
        report["strict_adapter"] = {"accepted": True, **adapter_report}
        report["audit"] = audit
        report["all_queries_hangul_share"] = hangul_share([r.query_ko for r in records])
        report["categories"] = dict(
            sorted(
                {
                    c: sum(r.category == c for r in records) for c in {r.category for r in records}
                }.items()
            )
        )
        report["shared_global_doc_ids_with_company"] = len(
            company_doc_ids & {d.global_doc_id for r in records for d in r.docs_ko}
        )
        report["overlap_with_company_policies"] = overlap(records, company, domain)
        domains[domain] = report
        print(f"{domain}: audited {len(records)} records", flush=True)
    pairwise = {}
    names = sorted(loaded)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            keys_a = {normalize(d.text) for r in loaded[a] for d in r.docs_ko}
            keys_b = {normalize(d.text) for r in loaded[b] for d in r.docs_ko}
            pairwise[f"{a}|{b}"] = {"exact_document_text_overlap": len(keys_a & keys_b)}
    result = {
        "stage": STAGE,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "archive_file_sha256": sha256_file(args.archive),
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "model_inference": False,
        "retrieval_or_metrics_computed": False,
        "text_in_report": False,
        "near_duplicate_sampling": {"seed": SEED, "size": NEAR_SAMPLE, "metric": "char3_jaccard"},
        "domains": domains,
        "transfer_domain_pairwise": pairwise,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
