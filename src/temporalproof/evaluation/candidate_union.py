"""Fixed train500 hybrid-prefix and character-candidate union."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.baseline import _write_json, evaluate_query, source_snapshot
from temporalproof.evaluation.candidate_depth import BOOTSTRAPS, SEED, SOURCE_SHA, coverage
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS, canonical_train_ids
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.retrieval.bm25 import Hit
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.targets import training_groups

CHAR_RANK_SHA = "4bfa4118a508a50335d88670590ee4e8bf638017258d474e7b8ee9402e2b04d2"


def union_ids(baseline: Sequence[int], character: Sequence[int]) -> list[int]:
    if (
        len(baseline) != 100
        or len(character) != 100
        or len(set(baseline)) != 100
        or len(set(character)) != 100
    ):
        raise ValueError("both candidate inputs must have 100 unique IDs")
    selected = list(baseline[:50])
    seen = set(selected)
    for doc_id in [*character, *baseline[50:]]:
        if doc_id not in seen:
            selected.append(doc_id)
            seen.add(doc_id)
        if len(selected) == 100:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-run", type=Path, default=Path("artifacts/m4/company_policies_train500_v1")
    )
    parser.add_argument(
        "--character-run", type=Path, default=Path("artifacts/m4/character_train500_v1")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    source = verify_source(args.train_run, SOURCE_SHA)
    rank_path = args.character_run / "expanded_ranks.jsonl"
    if sha256_file(rank_path) != CHAR_RANK_SHA:
        raise DatasetError("frozen character ranking differs")
    character_plan = json.loads((args.character_run / "plan.json").read_text())
    if (
        character_plan["experiment"] != "M4.9"
        or character_plan["partition"] != "train"
        or character_plan["query_count"] != 500
        or character_plan["validation_evaluated"]
        or character_plan["test_evaluated"]
        or character_plan["source_manifest_sha256"] != SOURCE_SHA
    ):
        raise DatasetError("character source scope differs")
    split_hash = sha256_file(DEFAULT_SPLIT)
    if any(
        m["split_sha256"] != split_hash or m["archive_sha256"] != ARCHIVE_SHA256
        for m in (source, character_plan)
    ):
        raise DatasetError("source archive or split differs")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    ids = canonical_train_ids(
        split,
        SimpleNamespace(seed=SEED, query_count=500),
        json.loads((args.train_run / "plan.json").read_text()),
    )
    fast = load_trec(args.train_run / "fast/run.trec", ids, 100)
    char_rows = read_rows(rank_path)
    if [row["query_id"] for row in char_rows] != ids:
        raise DatasetError("character query order differs")
    chars = {row["query_id"]: row["expanded_ids"] for row in char_rows}
    documents = {doc.global_doc_id for record in records for doc in record.docs_ko}
    if any(not set(rank) <= documents for rank in chars.values()):
        raise DatasetError("character source contains unknown document IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "stage": "M4.10",
        "partition": "train",
        "seed": SEED,
        "query_count": 500,
        "prefix": 50,
        "output_top_k": 100,
        "bootstrap_samples": BOOTSTRAPS,
        "primary_metric": "recall_at_100",
        "train_gate": "positive_paired_recall100_lower_bound",
        "construction": "hybrid50_then_character_unique_fill100_then_hybrid_fallback",
        "source_manifest_sha256": SOURCE_SHA,
        "character_rank_sha256": CHAR_RANK_SHA,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": split_hash,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "validation_evaluated": False,
        "test_evaluated": False,
        "new_neural_inference": False,
    }
    _write_json(args.output / "plan.json", protocol)
    rankings = {q: union_ids([hit.doc_id for hit in fast[q]], chars[q]) for q in ids}
    write_rows(
        args.output / "union_ranks.jsonl", [{"query_id": q, "ids": rankings[q]} for q in ids]
    )
    by_query = {record.index: record for record in records}
    qrels = "".join(
        f"{q}\t0\t{d}\t1\n" for q in ids for d in sorted(by_query[q].gold_docs_final_global)
    )
    if qrels.encode() != (args.train_run / "fast/qrels.tsv").read_bytes():
        raise DatasetError("cached qrels differ from published records")
    old_metrics = {r["query_id"]: r for r in read_rows(args.train_run / "fast/per_query.jsonl")}
    rows = []
    for q in ids:
        hits = [Hit(doc_id, 1 / rank) for rank, doc_id in enumerate(rankings[q], 1)]
        before, after = evaluate_query(by_query[q], fast[q]), evaluate_query(by_query[q], hits)
        if any(before[m] != old_metrics[q][m] for m in ALL_METRICS):
            raise DatasetError("baseline metric replay differs")
        if any(before[m] != after[m] for m in ALL_METRICS if m != "recall_at_100"):
            raise DatasetError("protected prefix metrics changed")
        gold = set(by_query[q].gold_docs_final_global)
        rows.append(
            {
                "query_id": q,
                "baseline": before,
                "union": after,
                "coverage": coverage({h.doc_id for h in fast[q]} & gold, set(rankings[q]) & gold),
            }
        )
    write_rows(args.output / "per_query.jsonl", rows)
    groups = training_groups(split)
    result = {**protocol, "group_count": len({groups[q] for q in ids})}
    result["coverage"] = {
        key: sum(row["coverage"][key] for row in rows) for key in rows[0]["coverage"]
    }
    result["metrics"] = {}
    for metric in ALL_METRICS:
        a = np.array([row["baseline"][metric] for row in rows])
        b = np.array([row["union"][metric] for row in rows])
        result["metrics"][metric] = {
            "baseline": float(a.mean()),
            "union": float(b.mean()),
            "delta": float((b - a).mean()),
            "paired_group_95_interval": grouped_interval(
                b - a, [groups[q] for q in ids], SEED, BOOTSTRAPS
            ),
        }
    result["train_gate_passed"] = (
        result["metrics"]["recall_at_100"]["paired_group_95_interval"][0] > 0
    )
    result["rankings_sha256"] = sha256_file(args.output / "union_ranks.jsonl")
    _write_json(args.output / "summary.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
