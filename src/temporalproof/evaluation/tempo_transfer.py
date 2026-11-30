"""Small fixed-method TEMPO Iota transfer with full-corpus primary retrieval."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import normalize
from temporalproof.data.tempo import CODE_REVISION, DATA_REVISION, PINS, load_iota, masked_ranking
from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.exact_start import query_day
from temporalproof.evaluation.gated_validation import gated_rank, rank_temporal
from temporalproof.evaluation.live_gate import PROTOCOL, PROTOCOL_SHA, load_protocol
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.pair_logistic import grams
from temporalproof.evaluation.pilot import write_rows
from temporalproof.retrieval.bm25 import BM25Retriever
from temporalproof.retrieval.dense import corpus_cache
from temporalproof.retrieval.document_time import analyze_document_time
from temporalproof.retrieval.encoder import DEFAULT_MODEL, E5Encoder
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.query_time import analyze_query_time
from temporalproof.routing.cross_validation import grouped_interval


def metrics(ranking, gold):
    return {
        "ndcg_at_10": ndcg_at_k(ranking, gold, 10),
        **{f"recall_at_{k}": recall_at_k(ranking, gold, k) for k in (10, 20, 100)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    protocol = load_protocol(PROTOCOL)
    models = Path("artifacts/m4/confirmation_train_remaining_v1/frozen_models.json")
    if sha256_file(models) != protocol["model_sha256"]:
        raise ValueError("frozen model changed")
    docs, examples, steps = load_iota()
    args.output.mkdir(parents=True)
    plan = {
        "stage": "M4.27",
        "dataset_revision": DATA_REVISION,
        "code_revision": CODE_REVISION,
        "source_files_sha256": PINS,
        "frozen_company_protocol_sha256": PROTOCOL_SHA,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "selected_query_ids": [e.id for e in examples],
        "domain": "iota",
        "selection": "smallest compressed domain corpus, all published main queries",
        "primary": "full corpus fixed gated versus hybrid nDCG10; descriptive transfer smoke",
        "secondary": "offline benchmark-masked BM25 diagnostic",
        "models": ["bm25", "dense", "hybrid", "always", "gated"],
        "refit": False,
        "query_guidance_used": False,
        "negative_ids_used_for_primary": False,
        "company_test_rescored": False,
        "seed": 1729,
        "bootstrap_samples": 2000,
        "split_policy": "HF split names are domains, not training/validation/test partitions",
        "official_reproduction": False,
        "llm_judge_used": False,
    }
    _write_json(args.output / "plan.json", plan)
    ordered = sorted(docs, key=lambda d: d.id)
    string_to_int = {d.id: i for i, d in enumerate(ordered)}
    documents = [Document(global_doc_id=i, text=d.content) for i, d in enumerate(ordered)]
    texts = {d.global_doc_id: d.text for d in documents}
    words = {i: set(normalize(t).split()) for i, t in texts.items()}
    trigrams = {i: grams(t) for i, t in texts.items()}
    dates = {i: analyze_document_time(t).start for i, t in texts.items()}
    state = json.loads(models.read_text())["temporal"]
    start = perf_counter()
    sparse = BM25Retriever(documents)
    sparse_build_ms = (perf_counter() - start) * 1000
    encoder = E5Encoder(DEFAULT_MODEL, batch_size=16, max_length=512)
    dense, cache = corpus_cache(documents, encoder, Path("artifacts/embeddings/tempo_iota_e5"))

    def ranker(query, hits):
        return rank_temporal(query, hits, words, trigrams, dates, state)

    predictions = []
    for example in examples:
        query = example.query
        bm25 = sparse.search(query, len(documents))
        semantic = dense.search(encoder.encode([query], kind="query")[0], 100)
        hybrid = reciprocal_rank_fusion([bm25[:100], semantic], 100, 60)
        always = ranker(query, hybrid)
        route, gated = gated_rank(query, hybrid, dates, ranker)
        if any({h.doc_id for h in mode} != {h.doc_id for h in hybrid} for mode in (always, gated)):
            raise ValueError("rerank candidate pool changed")
        predictions.append(
            {
                "query_id": example.id,
                "route": route,
                "bm25_full_ids": [h.doc_id for h in bm25],
                **{
                    name + "_ids": [h.doc_id for h in hits]
                    for name, hits in (
                        ("bm25", bm25[:100]),
                        ("dense", semantic),
                        ("hybrid", hybrid),
                        ("always", always),
                        ("gated", gated),
                    )
                },
            }
        )
    write_rows(args.output / "predictions.jsonl", predictions)
    # Gold/exclusion annotations enter scoring only after all inference outputs are saved.
    rows = []
    for example, row in zip(examples, predictions, strict=True):
        gold = {string_to_int[d] for d in example.gold_ids}
        excluded = {string_to_int[d] for d in example.negative_ids if d != "N/A"}
        results = {name: metrics(row[name + "_ids"], gold) for name in plan["models"]}
        results["bm25_benchmark_mask"] = metrics(
            masked_ranking(row["bm25_full_ids"], excluded)[:100], gold
        )
        rows.append({"query_id": example.id, "route": row["route"], **results})
    write_rows(args.output / "per_query.jsonl", rows)
    metric_names = list(rows[0]["hybrid"])
    means = {
        mode: {m: float(np.mean([r[mode][m] for r in rows])) for m in metric_names}
        for mode in [*plan["models"], "bm25_benchmark_mask"]
    }
    groups = [hashlib.sha256(normalize(e.query).encode()).hexdigest() for e in examples]
    delta = [r["gated"]["ndcg_at_10"] - r["hybrid"]["ndcg_at_10"] for r in rows]
    summary = {
        "plan": plan,
        "query_count": len(rows),
        "document_count": len(docs),
        "method_means": means,
        "routed_queries": sum(r["route"] for r in rows),
        "gated_minus_hybrid_ndcg": {
            "delta": float(np.mean(delta)),
            "paired_query_group_95_interval": grouped_interval(delta, groups, 1729, 2000),
        },
        "audit": {
            "document_fields": ["id", "content"],
            "example_fields": list(type(examples[0]).model_fields),
            "step_fields": sorted(steps[0]),
            "main_gold_count_histogram": dict(Counter(len(e.gold_ids) for e in examples)),
            "negative_counts": [len(e.negative_ids) for e in examples],
            "step_parent_rows": len(steps),
            "step_missing_positive_count": sum(
                len(set(step["gold_ids"]) - string_to_int.keys()) for step in steps
            ),
            "nested_step_missing_positive_count": sum(
                len(set(item["gold_ids"]) - string_to_int.keys())
                for step in steps
                for item in step["query_guidance"]["retrieval_plan"]
            ),
            "nested_retrieval_plan_steps": sum(
                len(s["query_guidance"]["retrieval_plan"]) for s in steps
            ),
            "step_and_main_ids_equal": {s["id"] for s in steps} == {e.id for e in examples},
            "query_precise_policy_day_count": sum(
                query_day(analyze_query_time(e.query)) is not None for e in examples
            ),
            "known_document_rule_start_count": sum(d is not None for d in dates.values()),
            "duplicate_query_text_count": len(groups) - len(set(groups)),
            "sample_document_count": min(40, len(ordered)),
            "sample_policy": "first40 lexical document IDs, all10 main queries",
            "license": "dataset card declares CC-BY-4.0; code repository has no license file",
            "native_valid_publication_ingestion_fields": False,
        },
    }
    _write_json(args.output / "summary.json", summary)
    _write_json(
        args.output / "resources.json",
        {
            "bm25_build_ms": sparse_build_ms,
            "embedding_cache": cache,
            "encoder_profile": encoder.profile(),
            "scope": "corpus-embedding build/cache and all query inference; not per-method latency",
        },
    )
    print(json.dumps({"means": means, "routes": summary["routed_queries"]}))


if __name__ == "__main__":
    main()
