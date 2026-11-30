"""E1: Rust versus Python Kiwi BM25 — bit-exact parity and single-thread latency.

Uses only passage and query text (train + validation queries); no qrels are read. Both
indexes share one Kiwi tokenization of the corpus and of each query. Per query, the two
scoring paths run in alternating order to avoid systematic warm-cache advantages.
"""

import argparse
import json
import platform
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.source import ARCHIVE_SHA256, DEFAULT_ARCHIVE, load_archive_records
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.retrieval.korean_bm25 import TOKENIZER_VERSION, KiwiTokenizer

STAGE = "E1"
DEPTH = 300
WARMUP = 20


def summarize_ms(seconds: Sequence[float]) -> dict:
    ms = 1000 * np.asarray(seconds)
    return {
        "mean": float(ms.mean()),
        "p50": float(np.percentile(ms, 50)),
        "p95": float(np.percentile(ms, 95)),
        "p99": float(np.percentile(ms, 99)),
    }


def python_top(index, doc_ids: np.ndarray, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
    scores = index.get_scores(tokens)
    order = np.lexsort((doc_ids, -scores))[:DEPTH]
    return scores, order


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    parser.add_argument("--query-limit", type=int, help="optional smoke limit")
    args = parser.parse_args(argv)
    from importlib.metadata import version

    from rank_bm25 import BM25Okapi
    from temporalproof_bm25 import Bm25Okapi

    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    by_id = {r.index: r for r in records}
    query_ids = split.query_ids("train") + split.query_ids("validation")
    if args.query_limit:
        query_ids = query_ids[: args.query_limit]
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)

    tokenizer = KiwiTokenizer()
    started = time.perf_counter()
    corpus = [tokenizer(d.text) for d in documents]
    corpus_tokenize = time.perf_counter() - started
    query_tokens, tokenize_seconds = [], []
    for q in query_ids:
        started = time.perf_counter()
        query_tokens.append(tokenizer(by_id[q].query_ko))
        tokenize_seconds.append(time.perf_counter() - started)

    started = time.perf_counter()
    python_index = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)
    python_build = time.perf_counter() - started
    started = time.perf_counter()
    rust_index = Bm25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)
    rust_build = time.perf_counter() - started

    for tokens in query_tokens[:WARMUP]:
        python_top(python_index, doc_ids, tokens)
        rust_index.top_k(tokens, DEPTH)

    python_seconds, rust_seconds = [], []
    score_mismatch = ranking_mismatch = 0
    for i, tokens in enumerate(query_tokens):
        timings = {}
        for side in ("python", "rust") if i % 2 == 0 else ("rust", "python"):
            started = time.perf_counter()
            if side == "python":
                py_scores, py_order = python_top(python_index, doc_ids, tokens)
            else:
                positions, rust_top_scores = rust_index.top_k(tokens, DEPTH)
            timings[side] = time.perf_counter() - started
        python_seconds.append(timings["python"])
        rust_seconds.append(timings["rust"])
        rust_scores = np.frombuffer(rust_index.scores(tokens), dtype="<f8")
        if not np.array_equal(rust_scores.view("<u8"), py_scores.astype("<f8").view("<u8")):
            score_mismatch += 1
        same_ids = np.array_equal(np.asarray(positions, dtype=np.int64), py_order)
        same_top = np.array_equal(
            np.asarray(rust_top_scores, dtype="<f8").view("<u8"),
            py_scores[py_order].astype("<f8").view("<u8"),
        )
        if not (same_ids and same_top):
            ranking_mismatch += 1

    python_ms, rust_ms = summarize_ms(python_seconds), summarize_ms(rust_seconds)
    result = {
        "stage": STAGE,
        "archive_sha256": ARCHIVE_SHA256,
        "tokenizer": TOKENIZER_VERSION,
        "kiwipiepy": version("kiwipiepy"),
        "rank_bm25": version("rank-bm25"),
        "temporalproof_bm25": version("temporalproof-bm25"),
        "bm25": {"k1": 1.5, "b": 0.75, "epsilon": 0.25},
        "query_partitions": ["train", "validation"],
        "query_count": len(query_ids),
        "corpus_passages": len(documents),
        "depth": DEPTH,
        "parity": {
            "queries_with_any_score_bit_difference": score_mismatch,
            "queries_with_top300_id_or_score_difference": ranking_mismatch,
            "average_idf_equal": rust_index.average_idf == python_index.average_idf,
        },
        "build_seconds": {
            "kiwi_corpus_tokenization": corpus_tokenize,
            "python_index": python_build,
            "rust_index": rust_build,
        },
        "per_query_ms": {
            "kiwi_query_tokenization": summarize_ms(tokenize_seconds),
            "python_score_and_top300": python_ms,
            "rust_score_and_top300": rust_ms,
        },
        "speedup_mean": python_ms["mean"] / rust_ms["mean"],
        "speedup_p95": python_ms["p95"] / rust_ms["p95"],
        "timing_scope": (
            "single process, sequential queries, alternating order per query, "
            f"{WARMUP} warmup queries; excludes I/O; machine shared with other jobs if noted"
        ),
        "machine": {"platform": platform.platform(), "processor": platform.processor()},
        "qrels_read": False,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"parity": result["parity"], "python": python_ms, "rust": rust_ms}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
