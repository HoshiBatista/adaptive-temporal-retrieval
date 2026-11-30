"""Audit published positives and weak-negative sampling within train query folds."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.model_selection import GroupKFold

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.candidate_depth import SEED, SOURCE_SHA
from temporalproof.evaluation.pilot import write_rows
from temporalproof.evaluation.qet_ablation import canonical_train_ids
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.routing.targets import training_groups


def weak_candidates(ranking, positive_ids, texts, limit=4):
    """Exclude exact normalized aliases of this query's published positives."""
    positive_texts = {normalize(texts[d]) for d in positive_ids}
    kept = []
    seen = set()
    for doc_id in ranking:
        key = normalize(texts[doc_id])
        if doc_id in positive_ids or key in positive_texts or key in seen:
            continue
        kept.append(doc_id)
        seen.add(key)
        if len(kept) == limit:
            break
    return kept


def stratified_candidates(ranking, positive_ids, texts):
    """Take one hash-selected weak example from each fixed 25-rank band."""
    if len(ranking) != 100 or len(set(ranking)) != 100:
        raise ValueError("requires 100 unique ranked IDs")
    positive_texts = {normalize(texts[d]) for d in positive_ids}
    seen = set()
    chosen = []
    for start in range(0, 100, 25):
        band = sorted(
            ranking[start : start + 25],
            key=lambda d: hashlib.sha256(f"{SEED}:weak-band:{d}".encode()).digest(),
        )
        for doc_id in band:
            text = normalize(texts[doc_id])
            if doc_id not in positive_ids and text not in positive_texts and text not in seen:
                chosen.append(doc_id)
                seen.add(text)
                break
    return chosen


def fold_map(ids, groups):
    ordered = sorted(ids)
    mapping = {}
    for fold, (_, held) in enumerate(
        GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            np.zeros(len(ordered)), groups=[groups[q] for q in ordered]
        )
    ):
        for index in held:
            mapping[ordered[index]] = fold
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-run", type=Path, default=Path("artifacts/m4/company_policies_train500_v1")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    source = verify_source(args.train_run, SOURCE_SHA)
    if source["archive_sha256"] != ARCHIVE_SHA256 or source["split_sha256"] != sha256_file(
        DEFAULT_SPLIT
    ):
        raise DatasetError("source data differs")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    ids = canonical_train_ids(
        split,
        SimpleNamespace(seed=SEED, query_count=500),
        json.loads((args.train_run / "plan.json").read_text()),
    )
    hits = load_trec(args.train_run / "fast/run.trec", ids, 100)
    by_query = {r.index: r for r in records}
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    groups = training_groups(split)
    folds = fold_map(ids, groups)
    args.output.mkdir(parents=True)
    protocol = {
        "stage": "M4.11",
        "partition": "train",
        "seed": SEED,
        "folds": 5,
        "query_count": 500,
        "source_manifest_sha256": SOURCE_SHA,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(DEFAULT_SPLIT),
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "negative_limit_per_query": 4,
        "negative_status": "unjudged weak examples",
        "sampling": "source rank, excluding own positive normalized text and duplicate text",
        "fold_assignment": {str(q): folds[q] for q in sorted(ids)},
        "model_training_executed": False,
    }
    _write_json(args.output / "plan.json", protocol)
    stats = Counter()
    query_rows = []
    for q in ids:
        positive = set(by_query[q].gold_docs_final_global)
        positive_texts = {normalize(texts[d]) for d in positive}
        ranked = [h.doc_id for h in hits[q]]
        unjudged = [d for d in ranked if d not in positive]
        cleaned = weak_candidates(ranked, positive, texts)
        aliases = [d for d in unjudged if normalize(texts[d]) in positive_texts]
        raw_four = unjudged[:4]
        stats.update(
            {
                "published_positive_pairs": len(positive),
                "positives_in_top100": len(set(ranked) & positive),
                "unjudged_occurrences": len(unjudged),
                "own_positive_text_alias_occurrences": len(aliases),
                "queries_with_positive_alias": int(bool(aliases)),
                "raw_four_alias_occurrences": len(set(raw_four) & set(aliases)),
                "clean_weak_pairs": len(cleaned),
                "queries_with_four_clean_weak_pairs": int(len(cleaned) == 4),
            }
        )
        query_rows.append(
            {
                "query_id": q,
                "fold": folds[q],
                "positives": sorted(positive),
                "raw_weak_ids": raw_four,
                "clean_weak_ids": cleaned,
            }
        )
    folds_report = []
    for fold in range(5):
        train = [row for row in query_rows if row["fold"] != fold]
        held = [row for row in query_rows if row["fold"] == fold]
        if {groups[r["query_id"]] for r in train} & {groups[r["query_id"]] for r in held}:
            raise DatasetError("group crosses a training boundary")
        folds_report.append(
            {
                "fold": fold,
                "fit_queries": len(train),
                "held_queries": len(held),
                "fit_positive_pairs": sum(len(r["positives"]) for r in train),
                "fit_clean_weak_pairs": sum(len(r["clean_weak_ids"]) for r in train),
            }
        )
    write_rows(args.output / "pair_ids.jsonl", query_rows)
    _write_json(
        args.output / "summary.json",
        {
            **protocol,
            "group_count": len({groups[q] for q in ids}),
            "counts": dict(stats),
            "fold_sizes": folds_report,
            "pairs_sha256": sha256_file(args.output / "pair_ids.jsonl"),
            "all_train_published_positive_pairs": sum(
                len(r.gold_docs_final_global)
                for r in records
                if r.index in set(split.query_ids("train"))
            ),
        },
    )


if __name__ == "__main__":
    main()
