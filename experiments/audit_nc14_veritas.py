"""Train-only content audit of the hash-pinned public Adaptive Knowledge release."""

import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from audit_nc13_temporal_data import summarize

ROOT = Path("data/raw/nc14_veritas_v1")
EXPORT = Path("experiments/results/nc14_veritas_audit_v1.json")
SHA = "d335c3ce8d317876adc8aa4a44364d6f1d7034a8160060bc313b6145492a52f9"
URL = "https://drive.usercontent.google.com/download?id=1qXgqbFT91EFSWJtB8Lzp2HckRF-izbPo&export=download"
PREFIX = "adaptive_knowledge_v6_0_public_release/"


def inspect():
    archive = ROOT / "release.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("publication archive SHA256 mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if sum(m.size for m in members) > 128 * 1024**2 or any(
            not (m.isfile() or m.isdir()) or ".." in Path(m.name).parts for m in members
        ):
            raise ValueError("unsafe or oversized archive")

        def table(name):
            return list(map(json.loads, tar.extractfile(PREFIX + f"dataset/{name}.jsonl")))

        docs = {r["document_id"]: r for r in table("documents")}
        chunks = {r["chunk_id"]: r for r in table("chunks")}
        evidence = {r["evidence_id"]: r for r in table("evidence")}
        facts = {r["version_id"]: r for r in table("facts")}
        selected, groups, split_counts = [], defaultdict(set), Counter()
        for line in tar.extractfile(PREFIX + "dataset/benchmark.jsonl"):
            # Scan only split/ID for held-out rows. Decode QA/gold content only for train50.
            split = re.search(rb'"split"\s*:\s*"([^"\\]+)"', line).group(1).decode()
            qid = re.search(rb'"item_id"\s*:\s*"([^"\\]+)"', line).group(1).decode()
            split_counts[split] += 1
            match = re.fullmatch(r"(.+)-(en|kk|ru)", qid)
            if not match:
                raise ValueError("candidate language-ID grouping unavailable")
            groups[match[1]].add(split)
            if split == "train" and len(selected) < 50:
                selected.append(json.loads(line))
        if len(selected) != 50:
            raise ValueError("train sample unavailable")
        checks, selected_facts = Counter(), []
        for query in selected:
            for eid in query["gold_evidence_ids"]:
                e = evidence[eid]
                chunk = chunks[e["chunk_id"]]
                checks["evidence_references"] += 1
                checks["chunk_relative_span_matches"] += (
                    chunk["text"][e["char_start"] : e["char_end"]] == e["text"]
                )
                checks["evidence_hash_matches"] += (
                    hashlib.sha256(e["text"].encode()).hexdigest() == e["content_sha256"]
                )
            for fid in query["gold_fact_version_ids"]:
                f = facts[fid]
                selected_facts.append(f)
                checks["gold_fact_versions"] += 1
                checks["gold_fact_open_ended"] += f["valid_to"] is None
                checks["gold_fact_start_equals_query_time"] += (
                    f["valid_from"] == query["query_time"]
                )
                for eid in f["evidence_ids"]:
                    doc = docs[evidence[eid]["document_id"]]
                    checks["fact_evidence_links"] += 1
                    checks["fact_start_equals_source_published_at"] += (
                        f["valid_from"] == doc["published_at"]
                    )
                    checks["linked_document_has_previous_version_id"] += bool(
                        doc["metadata"].get("law_gov_previous_version_id")
                    )
                for old_id in f["supersedes"]:
                    previous = facts[old_id]
                    checks["supersedes_references_resolved"] += 1
                    checks["previous_end_equals_current_start"] += (
                        previous["valid_to"] == f["valid_from"]
                    )
                    checks["previous_current_evidence_disjoint"] += set(
                        previous["evidence_ids"]
                    ).isdisjoint(f["evidence_ids"])
        return {
            "archive_sha256": SHA,
            "archive_bytes": archive.stat().st_size,
            "source": "https://www.mdpi.com/2227-7080/14/12/803",
            "release_version": "6.0",
            "card_and_license_sha256": {
                n: hashlib.sha256(tar.extractfile(PREFIX + n).read()).hexdigest()
                for n in ("README.md", "DATASET_CARD.md", "LICENSES.md", "manifest.json")
            },
            "common_corpus_counts": {
                "documents": len(docs),
                "chunks": len(chunks),
                "evidence": len(evidence),
                "fact_versions": len(facts),
            },
            "benchmark_split_metadata_counts": dict(split_counts),
            "candidate_item_id_stem_groups": len(groups),
            "candidate_stem_cross_split_groups": sum(len(v) > 1 for v in groups.values()),
            "grouping_note": "ID-stem audit only; semantic cross-stem overlap not ruled out.",
            "train50_schema": summarize(selected),
            "train50_scenarios": dict(Counter(q["scenario"] for q in selected)),
            "train50_languages": dict(Counter(q["language"] for q in selected)),
            "train50_variant_group_id_null": sum(q["variant_group_id"] is None for q in selected),
            "train50_gold_evidence_cardinality": dict(
                Counter(str(len(q["gold_evidence_ids"])) for q in selected)
            ),
            "fact_schema_fields": sorted(selected_facts[0]),
            "checks": dict(checks),
            "held_out_qa_gold_content_parsed": False,
            "benchmark_evaluator_executed": False,
            "new_retrieval_benchmark_executed": False,
            "native_fact_intervals_and_supersession_present": True,
            "independent_document_valid_time_semantics_established": False,
            "decision": "Fact-version candidate; document-validity gate unresolved.",
            "license_scope": "CC-BY4 annotations; per-source text rights; no raw redistribution.",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        if inspect() != json.loads(EXPORT.read_text())["audit"]:
            raise ValueError("archive audit replay mismatch")
        print({"train_queries_replayed": 50, "held_out_qa_parsed": False})
        return
    if EXPORT.exists() or not args.download:
        raise ValueError("explicit --download and absent export required")
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "release.tar.gz"
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            data = response.read(12 * 1024**2 + 1)
        if len(data) > 12 * 1024**2:
            raise ValueError("download cap exceeded")
        path.write_bytes(data)
    code = {"url": "https://api.github.com/repos/ai-dar/axionai"}
    try:
        with urlopen(
            Request(code["url"], headers={"User-Agent": "TemporalProof-audit"}), timeout=20
        ) as response:
            code["http_status"] = response.status
    except HTTPError as exc:
        code["http_status"] = exc.code
    result = {"audit": inspect(), "upstream_code_access": code, "raw_text_redistributed": False}
    EXPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["audit"]["checks"]))


if __name__ == "__main__":
    main()
