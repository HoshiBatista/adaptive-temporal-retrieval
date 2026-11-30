"""Train500 comparison of RRF input depths at a fixed top100 output budget."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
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
from temporalproof.evaluation.pilot import PilotConfig, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS, canonical_train_ids
from temporalproof.evaluation.rank_blend import load_trec, verify_source
from temporalproof.retrieval.bm25 import BM25Retriever, Hit
from temporalproof.retrieval.character import CharacterBM25
from temporalproof.retrieval.dense import DenseIndex
from temporalproof.retrieval.encoder import DEFAULT_MODEL, E5Encoder
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.targets import training_groups

SOURCE_SHA = "b3f0738a8e635f09930ae7aff8dfd368502ba73695c56fcedffe2a3f1d213049"
BASE_DEPTH, NEW_DEPTH, TOP_K = 100, 300, 100
SEED, BOOTSTRAPS = 1729, 2000
PRIMARY = "recall_at_100"


def fuse_depths(sparse: Sequence[Hit], dense: Sequence[Hit], offset: int):
    """Use the same ordered component lists for both arm depths."""
    if min(len(sparse), len(dense)) < NEW_DEPTH:
        raise ValueError("component rankings must cover the expanded depth")
    return {
        depth: reciprocal_rank_fusion([sparse[:depth], dense[:depth]], TOP_K, offset)
        for depth in (BASE_DEPTH, NEW_DEPTH)
    }


def coverage(before: set[int], after: set[int]) -> dict[str, int]:
    return {
        "baseline_zero": int(not before),
        "expanded_zero": int(not after),
        "rescued": int(not before and bool(after)),
        "lost_all": int(bool(before) and not after),
        "added_positives": len(after - before),
        "removed_positives": len(before - after),
    }


def cache_index(cache_root, source, documents):
    key = source["cache_key"]
    if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
        raise DatasetError("invalid source cache key")
    path = cache_root / key
    manifest_path = path / "manifest.json"
    if sha256_file(manifest_path) != source["cache_manifest_sha256"]:
        raise DatasetError("source embedding cache manifest mismatch")
    manifest = json.loads(manifest_path.read_text())
    for name in ("ids.npy", "embeddings.npy"):
        if sha256_file(path / name) != manifest["files_sha256"][name]:
            raise DatasetError("embedding cache checksum mismatch")
    ids = np.load(path / "ids.npy", allow_pickle=False)
    if not np.array_equal(ids, sorted(doc.global_doc_id for doc in documents)):
        raise DatasetError("source embedding IDs differ from full corpus")
    return DenseIndex(ids, np.load(path / "embeddings.npy", allow_pickle=False))


def latency(values):
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-run", type=Path, default=Path("artifacts/m4/company_policies_train500_v1")
    )
    parser.add_argument("--cache", type=Path, default=Path("artifacts/embeddings/e5_small"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--character-lexical", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    manifest = verify_source(args.train_run, SOURCE_SHA)
    split_hash = sha256_file(DEFAULT_SPLIT)
    if manifest["archive_sha256"] != ARCHIVE_SHA256 or manifest["split_sha256"] != split_hash:
        raise DatasetError("source archive/split differs")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    config = PilotConfig.model_validate_json((args.train_run / "config.json").read_text())
    if config.baseline.query_limit != 500 or config.baseline.top_k != TOP_K:
        raise DatasetError("source baseline dimensions differ")
    selection = SimpleNamespace(seed=SEED, query_count=500)
    plan = json.loads((args.train_run / "plan.json").read_text())
    ids = canonical_train_ids(split, selection, plan)
    source_fast = json.loads((args.train_run / "fast/manifest.json").read_text())
    expected = load_trec(args.train_run / "fast/run.trec", ids, TOP_K)
    by_query = {r.index: r for r in records}
    documents = [doc for r in records for doc in r.docs_ko]
    args.output.mkdir(parents=True, exist_ok=False)
    variant_depth = BASE_DEPTH if args.character_lexical else NEW_DEPTH
    protocol = {
        "partition": "train",
        "seed": SEED,
        "query_count": len(ids),
        "bootstrap_samples": BOOTSTRAPS,
        "baseline_depth": BASE_DEPTH,
        "expanded_depth": variant_depth,
        "lexical_variant": "nfkc_casefold_no_whitespace_trigram"
        if args.character_lexical
        else "whitespace",
        "experiment": "M4.9" if args.character_lexical else "M4.8",
        "output_top_k": TOP_K,
        "rrf_offset": config.rrf_offset,
        "primary_metric": PRIMARY,
        "train_gate": "paired_recall100_lower_bound_above_zero",
        "source_manifest_sha256": SOURCE_SHA,
        "split_sha256": split_hash,
        "archive_sha256": ARCHIVE_SHA256,
        "cache_manifest_sha256": source_fast["encoder_cache"]["cache_manifest_sha256"],
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "validation_evaluated": False,
        "test_evaluated": False,
    }
    _write_json(args.output / "plan.json", protocol)

    encoder = E5Encoder(
        args.model, batch_size=config.encoder_batch_size, max_length=config.encoder_max_length
    )
    started = perf_counter()
    dense = cache_index(args.cache, source_fast["encoder_cache"], documents)
    dense_load_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    sparse = BM25Retriever(
        documents, k1=config.baseline.k1, b=config.baseline.b, epsilon=config.baseline.epsilon
    )
    sparse_build_ms = (perf_counter() - started) * 1000
    character = None
    character_build_ms = None
    if args.character_lexical:
        started = perf_counter()
        character = CharacterBM25(
            documents, k1=config.baseline.k1, b=config.baseline.b, epsilon=config.baseline.epsilon
        )
    if character is not None:
        character_build_ms = (perf_counter() - started) * 1000
    warm = by_query[source_fast["warmup_query_id"]].query_ko
    for _ in range(config.baseline.warmup_queries):
        vector = encoder.encode([warm], kind="query")[0]
        fuse_depths(
            sparse.search(warm, NEW_DEPTH), dense.search(vector, NEW_DEPTH), config.rrf_offset
        )

    if character is not None:
        character.search(warm, TOP_K)
    rankings = {}
    common_ms, fusion_ms = [], {str(d): [] for d in (BASE_DEPTH, NEW_DEPTH)}
    for position, q in enumerate(ids, 1):
        query = by_query[q].query_ko
        started = perf_counter()
        vector = encoder.encode([query], kind="query")[0]
        lexical = sparse.search(query, NEW_DEPTH)
        semantic = dense.search(vector, NEW_DEPTH)
        common_ms.append((perf_counter() - started) * 1000)
        if character is not None:
            # Shared time contains both lexical searches in this diagnostic collection.
            started_character = perf_counter()
            character_hits = character.search(query, TOP_K)
            common_ms[-1] += (perf_counter() - started_character) * 1000
        rankings[q] = {}
        for depth in (BASE_DEPTH, NEW_DEPTH):
            started = perf_counter()
            hits = reciprocal_rank_fusion(
                [
                    character_hits
                    if character is not None and depth == NEW_DEPTH
                    else lexical[:depth],
                    semantic[: variant_depth if depth == NEW_DEPTH else depth],
                ],
                TOP_K,
                config.rrf_offset,
            )
            fusion_ms[str(depth)].append((perf_counter() - started) * 1000)
            if len(hits) != TOP_K:
                raise DatasetError("unexpected candidate budget")
            rankings[q][depth] = hits
        if rankings[q][BASE_DEPTH] != expected[q]:
            raise DatasetError(f"source RRF ranking or score differs for query {q}")

        if position % 100 == 0:
            print(f"Collected {position}/{len(ids)} queries", flush=True)

    # Gold is consumed only after both candidate lists exist.
    qrels = "".join(
        f"{q}\t0\t{d}\t1\n" for q in ids for d in sorted(by_query[q].gold_docs_final_global)
    )
    if qrels.encode() != (args.train_run / "fast/qrels.tsv").read_bytes():
        raise DatasetError("original qrels differ from cached labels")
    groups = training_groups(split)
    rows, ranking_rows = [], []
    for q in ids:
        record = by_query[q]
        a, b = (rankings[q][depth] for depth in (BASE_DEPTH, NEW_DEPTH))
        gold = set(record.gold_docs_final_global)
        a_ids, b_ids = {hit.doc_id for hit in a}, {hit.doc_id for hit in b}
        row = coverage(a_ids & gold, b_ids & gold)
        rows.append(
            {
                "query_id": q,
                "coverage": row,
                "overlap": len(a_ids & b_ids),
                "baseline": evaluate_query(record, a),
                "expanded": evaluate_query(record, b),
            }
        )
        ranking_rows.append({"query_id": q, "expanded_ids": [hit.doc_id for hit in b]})
    write_rows(args.output / "per_query.jsonl", rows)
    write_rows(args.output / "expanded_ranks.jsonl", ranking_rows)
    result = {
        **protocol,
        "source_baseline_parity_queries": len(ids),
        "group_count": len({groups[q] for q in ids}),
    }
    result["coverage"] = {key: sum(r["coverage"][key] for r in rows) for key in rows[0]["coverage"]}
    result["mean_shared_top100_ids"] = float(np.mean([r["overlap"] for r in rows]))
    result["metrics"] = {}
    for metric in ALL_METRICS:
        a = [r["baseline"][metric] for r in rows]
        b = [r["expanded"][metric] for r in rows]
        delta = np.array(b) - np.array(a)
        result["metrics"][metric] = {
            "baseline": float(np.mean(a)),
            "expanded": float(np.mean(b)),
            "delta": float(np.mean(delta)),
            "paired_group_95_interval": grouped_interval(
                delta, [groups[q] for q in ids], SEED, BOOTSTRAPS
            ),
        }
    result["train_gate_passed"] = result["metrics"][PRIMARY]["paired_group_95_interval"][0] > 0
    result["rankings_sha256"] = sha256_file(args.output / "expanded_ranks.jsonl")
    _write_json(args.output / "summary.json", result)
    _write_json(
        args.output / "timing.json",
        {
            "scope": (
                "serial shared GPU encoding plus both lexical arms and FAISS"
                if args.character_lexical
                else "serial warm collection with shared GPU encoding and depth300 CPU retrieval"
            ),
            "character_build_ms": character_build_ms,
            "shared": latency(common_ms),
            "fusion_only": {k: latency(v) for k, v in fusion_ms.items()},
            "sparse_build_ms": sparse_build_ms,
            "verified_cache_load_and_faiss_build_ms": dense_load_ms,
            "encoder": encoder.profile(),
        },
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
