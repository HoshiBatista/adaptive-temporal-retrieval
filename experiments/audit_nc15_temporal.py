"""Full-corpus version graph and train-only semantic audit; no held-out QA decoding."""

import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_nc14_veritas import PREFIX, ROOT, SHA

from temporalproof.data.source import sha256_file

EXPORT = Path("experiments/results/nc15_temporal_audit_v1.json")
ACQUISITION = Path("artifacts/nc15_temporal_sources_v1/acquisition.json")


def version_graph(documents):
    versions = {}
    for d in documents:
        version = d["metadata"].get("law_gov_version_id")
        if version:
            key = (d["language"], version)
            if key in versions:
                raise ValueError("ambiguous language/version identity")
            versions[key] = d
    counts = Counter(version_documents=len(versions))
    edges = {}
    families = defaultdict(list)
    for key, d in versions.items():
        m = d["metadata"]
        families[(d["language"], m["law_gov_version_family_id"])].append(key)
        previous = m.get("law_gov_previous_version_id")
        if not previous:
            continue
        counts["previous_links"] += 1
        target = (d["language"], previous)
        old = versions.get(target)
        if old is None:
            counts["unresolved_previous_links"] += 1
            continue
        edges[key] = target
        counts["resolved_previous_links"] += 1
        counts["same_family_links"] += (
            old["metadata"]["law_gov_version_family_id"] == m["law_gov_version_family_id"]
        )
        counts["strictly_earlier_publication_links"] += old["published_at"] < d["published_at"]
        counts["changed_content_links"] += old["content_sha256"] != d["content_sha256"]
        counts["publication_matches_version_date"] += (
            d["published_at"][:10] == m["law_gov_version_date"]
        )
    for start in edges:
        seen, current = set(), start
        while current in edges:
            if current in seen:
                raise ValueError("cycle in native version graph")
            seen.add(current)
            current = edges[current]
    return {
        "counts": dict(counts),
        "language_family_groups": len(families),
        "family_size_histogram": {
            str(k): v for k, v in Counter(map(len, families.values())).items()
        },
        "identity_policy": "(language, upstream version ID); never cross-language overwrite",
        "acyclic": True,
    }


def safe_chunk(chunk):
    """Strict input projection; fact store/annotation metadata never enters retrieval."""
    return {k: chunk[k] for k in ("chunk_id", "document_id", "text")}


def inspect():
    archive = ROOT / "release.tar.gz"
    if sha256_file(archive) != SHA:
        raise ValueError("original archive drift")
    with tarfile.open(archive, "r:gz") as tar:

        def table(name):
            return [json.loads(line) for line in tar.extractfile(PREFIX + f"dataset/{name}.jsonl")]

        docs = {d["document_id"]: d for d in table("documents")}
        chunks = {d["chunk_id"]: d for d in table("chunks")}
        evidence = {d["evidence_id"]: d for d in table("evidence")}
        facts = {d["version_id"]: d for d in table("facts")}
        train, stems, splits = [], defaultdict(set), Counter()
        for line in tar.extractfile(PREFIX + "dataset/benchmark.jsonl"):
            split = re.search(rb'"split"\s*:\s*"([^"\\]+)"', line).group(1).decode()
            qid = re.search(rb'"item_id"\s*:\s*"([^"\\]+)"', line).group(1).decode()
            match = re.fullmatch(r"(.+)-(en|kk|ru)", qid)
            if match is None:
                raise ValueError("unknown grouping schema")
            stems[match[1]].add(split)
            splits[split] += 1
            if split == "train":
                train.append(json.loads(line))
        if len(train) != 1002:
            raise ValueError("unexpected train coverage")
        checks = Counter(train_queries=len(train))
        for q in train:
            checks["unanswerable_empty_evidence"] += not bool(q["gold_evidence_ids"])
            for eid in q["gold_evidence_ids"]:
                e = evidence[eid]
                chunk = chunks[e["chunk_id"]]
                d = docs[e["document_id"]]
                checks["resolved_gold_evidence"] += 1
                checks["span_matches"] += (
                    chunk["text"][e["char_start"] : e["char_end"]] == e["text"]
                )
                checks["evidence_hash_matches"] += (
                    hashlib.sha256(e["text"].encode()).hexdigest() == e["content_sha256"]
                )
                checks["evidence_document_matches_chunk"] += (
                    e["document_id"] == chunk["document_id"]
                )
                checks["gold_evidence_published_after_query"] += d["published_at"] > q["query_time"]
            for fid in q["gold_fact_version_ids"]:
                f = facts[fid]
                checks["resolved_gold_facts"] += 1
                checks["gold_fact_has_query_annotation"] += (
                    f["metadata"].get("annotation_item_id") == q["item_id"]
                )
                checks["gold_fact_annotation_role_gold"] += (
                    f["metadata"].get("annotation_role") == "gold"
                )
                checks["gold_fact_open_ended"] += f["valid_to"] is None
                checks["gold_fact_active_at_query"] += f["valid_from"] <= q["query_time"] and (
                    f["valid_to"] is None or q["query_time"] < f["valid_to"]
                )
                for eid in f["evidence_ids"]:
                    d = docs[evidence[eid]["document_id"]]
                    checks["gold_fact_evidence_links"] += 1
                    checks["gold_fact_start_equals_publication"] += (
                        f["valid_from"] == d["published_at"]
                    )
                for previous in f["supersedes"]:
                    old = facts[previous]
                    checks["supersedes_resolved"] += 1
                    checks["supersedes_boundary_matches"] += old["valid_to"] == f["valid_from"]
                    checks["supersedes_same_annotation_item"] += (
                        old["metadata"].get("annotation_item_id") == q["item_id"]
                    )
        safe = [safe_chunk(c) for c in chunks.values()]
        safe_hash = hashlib.sha256(
            json.dumps(safe, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
    acquisition = json.loads(ACQUISITION.read_text())
    return {
        "archive_sha256": SHA,
        "version_graph": version_graph(list(docs.values())),
        "train_checks": dict(checks),
        "train_languages": dict(Counter(q["language"] for q in train)),
        "train_scenarios": dict(Counter(q["scenario"] for q in train)),
        "split_metadata_counts": dict(splits),
        "cross_split_id_stem_groups": sum(len(v) > 1 for v in stems.values()),
        "semantic_cross_stem_overlap_ruled_out": False,
        "safe_retrieval_projection": {
            "fields": sorted(safe[0]),
            "chunks": len(safe),
            "sha256": safe_hash,
            "uses_fact_store_or_annotation_metadata": False,
            "temporal_validity_inferred": False,
        },
        "source_access": acquisition,
        "source_access_sha256": sha256_file(ACQUISITION),
        "held_out_qa_gold_decoded": False,
        "official_evaluator_executed": False,
        "native_document_validity_gate_closed": False,
        "decision": "Structural chains verified; independent date semantics/evaluator blocked.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = {
        "audit": inspect(),
        "script_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(Path("docs/nc15_bounded_protocol.md")),
    }
    if args.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("audit/source replay mismatch")
        print("NC15 temporal audit replay passed")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["audit"]["train_checks"]))


if __name__ == "__main__":
    main()
