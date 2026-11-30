"""R2a: whitespace versus Kiwi morphology BM25 on development partitions.

Both arms use identical BM25 parameters, the full domain corpus and the same tie policy.
Nothing is tuned. The test partition is refused. Candidate lists are written for later
train-only hard-negative mining.
"""

import argparse
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    REVISION,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.data.timelyqa import QueryRecord
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.retrieval.bm25 import BM25Retriever
from temporalproof.retrieval.korean_bm25 import TOKENIZER_VERSION, KiwiTokenizer, TokenizedBM25
from temporalproof.routing.cross_validation import grouped_interval

STAGE = "R2a"
PARTITIONS = ("train", "validation")
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
SEED = 1729
BOOTSTRAP_SAMPLES = 2000
CANDIDATE_DEPTH = 300
METRICS = ("ndcg_at_10", "recall_at_10", "recall_at_100", "recall_at_300")
ARMS = ("whitespace", "kiwi")
Scorer = Callable[[str], np.ndarray]


def rank(scores: np.ndarray, doc_ids: np.ndarray, depth: int) -> list[int]:
    return [int(doc_ids[i]) for i in np.lexsort((doc_ids, -scores))[:depth]]


def query_metrics(ranking: Sequence[int], relevant: set[int]) -> dict[str, float]:
    return {
        "ndcg_at_10": ndcg_at_k(ranking, relevant, 10),
        "recall_at_10": recall_at_k(ranking, relevant, 10),
        "recall_at_100": recall_at_k(ranking, relevant, 100),
        "recall_at_300": recall_at_k(ranking, relevant, 300),
    }


def compare(rows: Sequence[dict], groups: Mapping[int, str], control: str, candidate: str):
    labels = [groups[r["query_id"]] for r in rows]
    result = {}
    for metric in METRICS:
        a = np.array([r[control][metric] for r in rows])
        b = np.array([r[candidate][metric] for r in rows])
        delta = b - a
        result[metric] = {
            control: float(a.mean()),
            candidate: float(b.mean()),
            "delta": float(delta.mean()),
            "paired_group_95_interval": grouped_interval(delta, labels, SEED, BOOTSTRAP_SAMPLES),
        }
    ndcg = [r[candidate]["ndcg_at_10"] - r[control]["ndcg_at_10"] for r in rows]
    result["ndcg_gains_regressions_unchanged"] = [
        sum(d > 1e-12 for d in ndcg),
        sum(d < -1e-12 for d in ndcg),
        sum(abs(d) <= 1e-12 for d in ndcg),
    ]
    for arm in (control, candidate):
        result[f"{arm}_queries_without_positive_in_top100"] = sum(
            r[arm]["recall_at_100"] == 0 for r in rows
        )
    return result


def evaluate(
    records: Sequence[QueryRecord],
    query_ids: Sequence[int],
    scorers: Mapping[str, tuple[Scorer, np.ndarray]],
) -> tuple[list[dict], dict[str, dict[int, list[int]]], dict[str, float]]:
    by_id = {r.index: r for r in records}
    rows, candidates = [], {arm: {} for arm in scorers}
    seconds = dict.fromkeys(scorers, 0.0)
    for query_id in query_ids:
        record = by_id[query_id]
        relevant = set(record.gold_docs_final_global)
        row = {"query_id": query_id}
        for arm, (score, doc_ids) in scorers.items():
            started = time.perf_counter()
            ranking = rank(score(record.query_ko), doc_ids, CANDIDATE_DEPTH)
            seconds[arm] += time.perf_counter() - started
            row[arm] = query_metrics(ranking, relevant)
            candidates[arm][query_id] = ranking
        rows.append(row)
    return rows, candidates, seconds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    args = parser.parse_args(argv)
    split_hash = sha256_file(args.split)
    if split_hash != SPLIT_SHA256:
        parser.error("R2a requires the frozen Company Policies split")
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    documents = [doc for record in records for doc in record.docs_ko]
    started = time.perf_counter()
    whitespace = BM25Retriever(documents)
    whitespace_build = time.perf_counter() - started
    started = time.perf_counter()
    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    kiwi_build = time.perf_counter() - started
    scorers = {
        "whitespace": (lambda q: whitespace.index.get_scores(q.split()), whitespace.doc_ids),
        "kiwi": (kiwi.scores, kiwi.doc_ids),
    }
    results = {}
    for partition in PARTITIONS:
        groups = {q: f"{partition}:{min(g)}" for g in split.groups[partition] for q in g}
        ids = split.query_ids(partition)
        rows, candidates, seconds = evaluate(records, ids, scorers)
        results[partition] = {
            "query_count": len(rows),
            "group_count": len(set(groups.values())),
            "kiwi_vs_whitespace": compare(rows, groups, "whitespace", "kiwi"),
            "mean_query_ms": {arm: 1000 * s / len(rows) for arm, s in seconds.items()},
        }
        with (args.output_dir / f"{partition}_per_query.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        for arm, lists in candidates.items():
            with (args.output_dir / f"{partition}_{arm}_top{CANDIDATE_DEPTH}.jsonl").open(
                "x"
            ) as stream:
                for query_id, ranking in lists.items():
                    stream.write(json.dumps({"query_id": query_id, "ranking": ranking}) + "\n")

    source = source_snapshot(Path.cwd())
    import kiwipiepy

    summary = {
        "stage": STAGE,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": split_hash,
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "git_commit": source["git_commit"],
        "git_dirty": source["git_dirty"],
        "partitions": list(PARTITIONS),
        "test_partition_analyzed": False,
        "bm25": {"k1": 1.5, "b": 0.75, "epsilon": 0.25, "tuned": False},
        "arms": {
            "whitespace": "str.split tokens (M1/R1 policy)",
            "kiwi": f"{TOKENIZER_VERSION}; kiwipiepy {kiwipiepy.__version__}",
        },
        "corpus": "full_domain_union, 30000 passages, no deduplication",
        "candidate_depth": CANDIDATE_DEPTH,
        "index_build_seconds": {"whitespace": whitespace_build, "kiwi": kiwi_build},
        "timing_scope": "single-process CPU scoring+sorting per query, excludes tokenizer load",
        "bootstrap": {"seed": SEED, "samples": BOOTSTRAP_SAMPLES, "unit": "split group"},
        "results": results,
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({p: r["kiwi_vs_whitespace"]["ndcg_at_10"] for p, r in results.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
