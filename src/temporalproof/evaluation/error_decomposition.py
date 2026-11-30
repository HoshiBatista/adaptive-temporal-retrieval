"""R1 diagnostic: separate candidate misses, version confusions and text-identity limits.

Development partitions only. The test partition is refused before any record is read
for labels. Record-local passage lists (``docs_ko``) are used solely as a diagnostic
"oracle pool" that isolates version selection; no deployable ranker may use them.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence, Set
from datetime import datetime
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    REVISION,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, verify_split
from temporalproof.data.timelyqa import Document, QueryRecord, parse_timestamp
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.retrieval.bm25 import BM25Retriever
from temporalproof.retrieval.query_time import analyze_query_time
from temporalproof.routing.cross_validation import grouped_interval

STAGE = "R1"
PARTITIONS = ("train", "validation")
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
SEED = 1729
BOOTSTRAP_SAMPLES = 2000
POOL_DEPTH = 100
JACCARD_THRESHOLDS = (0.3, 0.5, 0.7)
POOL_RANKERS = ("bm25", "known_at_recency", "date_overlap")

Group = tuple[int, int]  # (members, positives)


def expected_gains(groups: Sequence[Group], k: int) -> list[float]:
    """Best expected per-position gains for a scorer that is constant inside each group.

    Ordering groups by positive density maximizes expected DCG; members of one group are
    in uniformly random order, so each occupied position gains the group's density.
    """
    if k < 1 or any(size < 1 or not 0 <= positives <= size for size, positives in groups):
        raise ValueError("invalid groups or cutoff")
    gains: list[float] = []
    for size, positives in sorted(groups, key=lambda g: -g[1] / g[0]):
        gains.extend([positives / size] * min(size, k - len(gains)))
        if len(gains) == k:
            break
    return gains + [0.0] * (k - len(gains))


def gains_ndcg(gains: Sequence[float], relevant_count: int) -> float:
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(gains), relevant_count)))
    actual = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    return actual / ideal if ideal else 0.0


def identity_groups(relevant: Set[int], members: Mapping[str, Sequence[int]], key_of) -> list:
    """Groups of identical normalized text that contain at least one positive."""
    keys = {key_of[doc_id] for doc_id in relevant}
    return [(len(members[key]), len(set(members[key]) & relevant)) for key in sorted(keys)]


def char_trigrams(text: str) -> frozenset[str]:
    compact = "".join(normalize(text).split())
    return frozenset(compact[i : i + 3] for i in range(len(compact) - 2))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def outcome_category(ranking: Sequence[int], relevant: Set[int]) -> str:
    if set(ranking[:10]) & relevant:
        return "positive_in_top10"
    if set(ranking[:POOL_DEPTH]) & relevant:
        return "positive_in_pool_below_top10"
    return "no_positive_in_pool"


def explicit_dates(text: str) -> frozenset[tuple[str, datetime]]:
    parsed = analyze_query_time(text)
    return frozenset(
        (m.precision, m.lower)
        for m in parsed.mentions
        if m.status == "explicit" and m.lower is not None
    )


def rank_pool(
    ranker: str,
    record: QueryRecord,
    bm25: Mapping[int, float],
    doc_dates: Mapping[int, frozenset],
) -> list[int]:
    """Order the record-local pool; ties always fall back to BM25 then ID."""
    docs = record.docs_ko
    fallback = {d.global_doc_id: (-bm25[d.global_doc_id], d.global_doc_id) for d in docs}
    if ranker == "bm25":
        key = lambda d: fallback[d.global_doc_id]  # noqa: E731
    elif ranker == "known_at_recency":
        asked = parse_timestamp(record.query_insert_time)

        def key(d: Document):
            inserted = parse_timestamp(d.doc_insert_time)
            if inserted is None or asked is None:
                tier, stamp = 2, 0.0
            elif inserted <= asked:
                tier, stamp = 0, -inserted.timestamp()
            else:
                tier, stamp = 1, inserted.timestamp()
            return (tier, stamp, *fallback[d.global_doc_id])
    elif ranker == "date_overlap":
        query_dates = explicit_dates(record.query_ko)

        def key(d: Document):
            return (-len(query_dates & doc_dates[d.global_doc_id]), *fallback[d.global_doc_id])
    else:
        raise ValueError(f"unknown pool ranker: {ranker}")
    return [d.global_doc_id for d in sorted(docs, key=key)]


def analyze_query(
    record: QueryRecord,
    scores: np.ndarray,
    doc_ids: np.ndarray,
    position: Mapping[int, int],
    text_key: Mapping[int, str],
    members: Mapping[str, Sequence[int]],
    grams: Mapping[int, frozenset[str]],
    doc_dates: Mapping[int, frozenset],
) -> dict:
    relevant = set(record.gold_docs_final_global)
    order = np.lexsort((doc_ids, -scores))[:POOL_DEPTH]
    ranking = [int(doc_ids[i]) for i in order]
    gold_grams = [grams[d] for d in sorted(relevant)]
    confusers = []
    for doc_id in ranking[:10]:
        if doc_id not in relevant:
            confusers.append(max(jaccard(grams[doc_id], g) for g in gold_grams))
    local = {d.global_doc_id for d in record.docs_ko}
    pool_keys = defaultdict(list)
    for doc_id in sorted(local):
        pool_keys[text_key[doc_id]].append(doc_id)
    bm25 = {doc_id: float(scores[position[doc_id]]) for doc_id in local}
    pool = {}
    for ranker in POOL_RANKERS:
        ranked = rank_pool(ranker, record, bm25, doc_dates)
        pool[ranker] = {
            "ndcg_at_10": ndcg_at_k(ranked, relevant, 10),
            "success_at_1": float(ranked[0] in relevant),
        }
    for name, groups in (
        ("random_expected", [(len(local), len(relevant))]),
        ("text_identity_ceiling", identity_groups(relevant, pool_keys, text_key)),
    ):
        gains = expected_gains(groups, 10)
        pool[name] = {"ndcg_at_10": gains_ndcg(gains, len(relevant)), "success_at_1": gains[0]}
    corpus_gains = expected_gains(identity_groups(relevant, members, text_key), POOL_DEPTH)
    return {
        "query_id": record.index,
        "category": record.category,
        "relevant_count": len(relevant),
        "outcome": outcome_category(ranking, relevant),
        "bm25": {
            "ndcg_at_10": ndcg_at_k(ranking, relevant, 10),
            "recall_at_10": recall_at_k(ranking, relevant, 10),
            "recall_at_100": recall_at_k(ranking, relevant, 100),
        },
        "corpus_text_identity_ceiling": {
            "ndcg_at_10": gains_ndcg(corpus_gains[:10], len(relevant)),
            "recall_at_10": sum(corpus_gains[:10]) / len(relevant),
        },
        "top10_nonrelevant": len(confusers),
        "top10_nonrelevant_same_record": sum(
            d in local and d not in relevant for d in ranking[:10]
        ),
        "top10_nonrelevant_jaccard_at_least": {
            str(t): sum(j >= t for j in confusers) for t in JACCARD_THRESHOLDS
        },
        "pool": pool,
    }


def _metric_paths(row: dict) -> dict[str, float]:
    flat = {f"bm25.{k}": v for k, v in row["bm25"].items()}
    flat |= {f"corpus_ceiling.{k}": v for k, v in row["corpus_text_identity_ceiling"].items()}
    for ranker, metrics in row["pool"].items():
        flat |= {f"pool.{ranker}.{k}": v for k, v in metrics.items()}
    return flat


def summarize(rows: Sequence[dict], groups: Mapping[int, str]) -> dict:
    labels = [groups[r["query_id"]] for r in rows]
    flat = [_metric_paths(r) for r in rows]
    metrics = {}
    for name in flat[0]:
        values = np.array([f[name] for f in flat])
        metrics[name] = {
            "mean": float(values.mean()),
            "group_95_interval": grouped_interval(values, labels, SEED, BOOTSTRAP_SAMPLES),
        }
    contrasts = {}
    for name, (candidate, control) in {
        "corpus_ceiling_minus_bm25_ndcg": ("corpus_ceiling.ndcg_at_10", "bm25.ndcg_at_10"),
        "pool_ceiling_minus_bm25_ndcg": (
            "pool.text_identity_ceiling.ndcg_at_10",
            "pool.bm25.ndcg_at_10",
        ),
        "pool_bm25_minus_random_ndcg": ("pool.bm25.ndcg_at_10", "pool.random_expected.ndcg_at_10"),
        "pool_date_overlap_minus_bm25_ndcg": (
            "pool.date_overlap.ndcg_at_10",
            "pool.bm25.ndcg_at_10",
        ),
        "pool_recency_minus_bm25_ndcg": (
            "pool.known_at_recency.ndcg_at_10",
            "pool.bm25.ndcg_at_10",
        ),
    }.items():
        delta = np.array([f[candidate] - f[control] for f in flat])
        contrasts[name] = {
            "mean": float(delta.mean()),
            "paired_group_95_interval": grouped_interval(delta, labels, SEED, BOOTSTRAP_SAMPLES),
        }
    nonrelevant = sum(r["top10_nonrelevant"] for r in rows)
    confusion = {
        "top10_nonrelevant_total": nonrelevant,
        "same_record_share": sum(r["top10_nonrelevant_same_record"] for r in rows)
        / max(1, nonrelevant),
        "jaccard_at_least_share": {
            str(t): sum(r["top10_nonrelevant_jaccard_at_least"][str(t)] for r in rows)
            / max(1, nonrelevant)
            for t in JACCARD_THRESHOLDS
        },
    }
    by_category = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r)
    return {
        "query_count": len(rows),
        "group_count": len(set(labels)),
        "outcomes": dict(sorted(Counter(r["outcome"] for r in rows).items())),
        "metrics": metrics,
        "contrasts": contrasts,
        "top10_confusion": confusion,
        "by_category": {
            name: {
                "query_count": len(items),
                "bm25_ndcg_at_10": float(np.mean([r["bm25"]["ndcg_at_10"] for r in items])),
                "pool_date_overlap_ndcg_at_10": float(
                    np.mean([r["pool"]["date_overlap"]["ndcg_at_10"] for r in items])
                ),
                "pool_ceiling_ndcg_at_10": float(
                    np.mean([r["pool"]["text_identity_ceiling"]["ndcg_at_10"] for r in items])
                ),
            }
            for name, items in sorted(by_category.items())
        },
    }


def run(records: Sequence[QueryRecord], split: SplitManifest, partitions: Sequence[str]):
    if not set(partitions) <= set(PARTITIONS) or not partitions:
        raise ValueError("R1 analyzes development partitions only; test is refused")
    documents = [doc for record in records for doc in record.docs_ko]
    retriever = BM25Retriever(documents)
    position = {int(d): i for i, d in enumerate(retriever.doc_ids)}
    text_key = {d.global_doc_id: normalize(d.text) for d in documents}
    members: dict[str, list[int]] = defaultdict(list)
    for doc_id, key in sorted(text_key.items()):
        members[key].append(doc_id)
    grams = {d.global_doc_id: char_trigrams(d.text) for d in documents}
    by_id = {r.index: r for r in records}
    results, per_query = {}, {}
    for partition in partitions:
        groups = {q: f"{partition}:{min(g)}" for g in split.groups[partition] for q in g}
        rows = []
        for query_id in split.query_ids(partition):
            record = by_id[query_id]
            local_dates = {d.global_doc_id: explicit_dates(d.text) for d in record.docs_ko}
            scores = retriever.index.get_scores(record.query_ko.split())
            rows.append(
                analyze_query(
                    record,
                    scores,
                    retriever.doc_ids,
                    position,
                    text_key,
                    members,
                    grams,
                    local_dates,
                )
            )
        results[partition] = summarize(rows, groups)
        per_query[partition] = rows
    return results, per_query


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, required=True, help="new summary JSON path")
    parser.add_argument("--per-query", type=Path, help="optional new per-query JSONL path")
    args = parser.parse_args(argv)
    split_hash = sha256_file(args.split)
    if split_hash != SPLIT_SHA256:
        parser.error("R1 requires the frozen Company Policies split")
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    results, per_query = run(records, split, PARTITIONS)
    source = source_snapshot(Path.cwd())
    summary = {
        "stage": STAGE,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": split_hash,
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "git_commit": source["git_commit"],
        "git_dirty": source["git_dirty"],
        "module_sha256": sha256_file(Path(__file__)),
        "partitions": list(PARTITIONS),
        "test_partition_analyzed": False,
        "first_stage": "bm25_whitespace_k1_1.5_b_0.75_full_domain_corpus",
        "pool_depth": POOL_DEPTH,
        "oracle_pool": "record-local docs_ko; diagnostic only, never an inference input",
        "text_identity": "NFKC casefold collapsed-whitespace exact text (splits.normalize)",
        "jaccard": "character trigrams after whitespace removal",
        "bootstrap": {"seed": SEED, "samples": BOOTSTRAP_SAMPLES, "unit": "split group"},
        "neural_inference": False,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    if args.per_query:
        args.per_query.parent.mkdir(parents=True, exist_ok=True)
        with args.per_query.open("x", encoding="utf-8") as stream:
            for partition, rows in per_query.items():
                for row in rows:
                    stream.write(json.dumps({"partition": partition, **row}, sort_keys=True))
                    stream.write("\n")
    print(json.dumps({p: r["metrics"]["bm25.ndcg_at_10"] for p, r in results.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
