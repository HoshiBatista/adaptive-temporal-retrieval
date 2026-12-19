"""Bounded CUDA candidate-allocation pilot on N1-inner0 train score queries."""

import argparse
import gc
import hashlib
import json
import re
import signal
import subprocess
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from nc16_candidates import balanced_pool

from temporalproof.data.source import DEFAULT_ARCHIVE, MEMBER, sha256_file, verify_archive
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion

ROOT = Path("artifacts/nc16_candidates_v1")
PLAN = Path("configs/experiments/nc16_candidates_v1.json")
EXPORT = Path("experiments/results/nc16_candidates_v1.json")
REFERENCE = Path("artifacts/router_nested_cuda_v1/inner0")
LEXICAL = Path("artifacts/router_nested_cuda_v1/prepare")
PROTOCOL = Path("docs/nc16_candidate_protocol.md")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_new(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def field(line, name):
    if name not in {"index", "query_ko", "docs_ko", "gold_docs_final_global"}:
        raise ValueError("unsupported projected field")
    match = re.search(r'"' + name + r'"\s*:\s*', line)
    if match is None:
        raise ValueError("required source field absent")
    return json.JSONDecoder().raw_decode(line, match.end())[0]


def projected_inputs(ids, *, labels=False):
    """Corpus projection is shared; only selected training QA/gold is decoded."""
    verify_archive(DEFAULT_ARCHIVE)
    texts, queries, gold = {}, {}, {}
    with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(MEMBER) as stream:
        for raw in stream:
            line = raw.decode("utf-8")
            q = field(line, "index")
            if not labels:
                for d in field(line, "docs_ko"):
                    doc = Document.model_validate(d)
                    if doc.global_doc_id in texts and texts[doc.global_doc_id] != doc.text:
                        raise ValueError("conflicting shared document identity")
                    texts[doc.global_doc_id] = doc.text
            if q in ids:
                if labels:
                    gold[q] = set(field(line, "gold_docs_final_global"))
                else:
                    queries[q] = field(line, "query_ko")
    if (set(gold) if labels else set(queries)) != set(ids):
        raise ValueError("training projection coverage drift")
    return gold if labels else (dict(sorted(texts.items())), queries)


def make_plan():
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    ref = read(REFERENCE / "summary.json")
    prior = read(Path("configs/experiments/nc9_matched_steps_v1.json"))
    if sha256_file(REFERENCE / "summary.json") != prior["reference_summary_sha256"]:
        raise ValueError("reference summary drift")
    ids, fit = ref["fold"]["score_ids"], set(ref["fold"]["fit_ids"])
    groups = {q: str(min(g)) for g in split.groups["train"] for q in g}
    if len(ids) != 409 or not set(ids) <= groups.keys() or set(ids) & fit:
        raise ValueError("requires separated N1 training score fold")
    if any(set(g) & set(ids) and set(g) & fit for g in split.groups["train"]):
        raise ValueError("model-fit group overlaps score fold")
    texts, _ = projected_inputs(set(ids))
    digest = hashlib.sha256()
    for d, text in texts.items():
        digest.update(f"{d}\0{text}\0".encode())
    cache = Path("artifacts/nc12_service_cache") / (
        f"company_policies-{ref['r2b_checkpoint_sha256'][:16]}-{digest.hexdigest()[:16]}.npy"
    )
    vectors = np.load(cache, mmap_mode="r", allow_pickle=False)
    if (
        vectors.shape != (len(texts), 384)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("invalid cached normalized corpus embeddings")
    lexical_summary = read(LEXICAL / "summary.json")
    if sha256_file(LEXICAL / "lexical.jsonl") != lexical_summary["lexical_sha256"]:
        raise ValueError("verified lexical cache drift")
    files = [
        DEFAULT_ARCHIVE,
        DEFAULT_SPLIT,
        REFERENCE / "summary.json",
        REFERENCE / "predictions.jsonl",
        LEXICAL / "summary.json",
        LEXICAL / "lexical.jsonl",
        cache,
        PROTOCOL,
        Path("experiments/run_nc16_candidates.py"),
        Path("experiments/nc16_candidates.py"),
    ]
    for kind, expected in (
        ("r2b", ref["r2b_checkpoint_sha256"]),
        ("r3", ref["r3_checkpoint_sha256"]),
    ):
        checkpoint = REFERENCE / f"{kind}_checkpoint/model.safetensors"
        if sha256_file(checkpoint) != expected:
            raise ValueError("model checksum mismatch")
        files.extend([checkpoint, checkpoint.parent / "config.json"])
    return {
        "queries": ids,
        "group_of": {str(q): groups[q] for q in ids},
        "corpus": len(texts),
        "vectors": str(cache),
        "cache_probe_ids": sorted(
            texts, key=lambda d: hashlib.sha256(f"1729:{d}".encode()).hexdigest()
        )[:64],
        "hashes": {str(p): sha256_file(p) for p in files},
        "encoder_sha256": ref["r2b_checkpoint_sha256"],
        "reranker_sha256": ref["r3_checkpoint_sha256"],
        "seed": 1729,
        "candidate_depth": 300,
        "pool": 100,
        "protected_prefix": 10,
        "query_tokens": 128,
        "passage_tokens": 512,
        "pair_tokens": 384,
        "batch_size": 64,
        "rrf_offset": 60,
        "fusion_alpha": 0.25,
        "wall_cap_seconds": 1200,
        "primary_family_size": 2,
        "new_validation_test_external_gold_opened": False,
        "scope": "previously observed official-train score fold; development only",
    }


def verify_inputs(plan):
    for path, digest in plan["hashes"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"frozen execution input changed: {path}")


def run():
    import torch

    from temporalproof.retrieval.pair_tokenizer import LongestFirstPairTokenizer
    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.retrieval.portable_encoder import PortableE5
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    if ROOT.exists():
        raise ValueError("output root exists; no implicit retry")
    plan = read(PLAN)
    verify_inputs(plan)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("run requires clean committed source")
    ROOT.mkdir()

    def stop(signum, frame):
        raise KeyboardInterrupt("GPU workload interrupted; no automatic continuation")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    started = time.monotonic()
    write_new(
        ROOT / "execution.json",
        {
            "commit": source,
            "plan_sha256": sha256_file(PLAN),
            "started_utc": datetime.now(UTC).isoformat(),
        },
    )

    def check_time():
        if time.monotonic() - started > plan["wall_cap_seconds"]:
            raise TimeoutError("bounded GPU workload exceeded cap; partial traces preserved")

    try:
        texts, queries = projected_inputs(set(plan["queries"]))
        doc_ids = np.array(list(texts), dtype=np.int64)
        vectors = np.load(plan["vectors"], mmap_mode="r", allow_pickle=False)
        encoder = PortableE5(REFERENCE / "r2b_checkpoint", device="cuda", seed=1729)
        probe = encoder.encode(
            [texts[d] for d in plan["cache_probe_ids"]],
            kind="passage",
            max_length=512,
            batch_size=64,
        )
        positions = {int(d): i for i, d in enumerate(doc_ids)}
        error = float(
            np.max(np.abs(probe - vectors[[positions[d] for d in plan["cache_probe_ids"]]]))
        )
        if error > 1e-5:
            raise ValueError("fresh CUDA corpus probe disagrees with cache")
        tick = time.monotonic()
        query_vectors = encoder.encode(
            [queries[q] for q in plan["queries"]], kind="query", max_length=128, batch_size=64
        )
        query_seconds = time.monotonic() - tick
        np.save(ROOT / "query_vectors.npy", query_vectors)
        hardware_encoder = device_profile(torch, "cuda")
        del encoder, probe
        gc.collect()
        torch.cuda.empty_cache()
        check_time()
        lexical = {
            r["query_id"]: [Hit(int(d), float(s)) for d, s in r["hits"]]
            for r in rows(LEXICAL / "lexical.jsonl")
        }
        tick = time.monotonic()
        dense = dense_rankings(query_vectors, vectors, doc_ids, 300)
        components, pools = [], []
        for q, semantic in zip(plan["queries"], dense, strict=True):
            sparse = lexical[q]
            rrf = [h.doc_id for h in reciprocal_rank_fusion([sparse, semantic], 100, 60)]
            sparse_ids, dense_ids = [h.doc_id for h in sparse], [h.doc_id for h in semantic]
            balanced = balanced_pool(sparse_ids, dense_ids, rrf)
            components.append({"query_id": q, "sparse": sparse_ids, "dense": dense_ids})
            pools.append({"query_id": q, "rrf": rrf, "balanced": balanced})
        ranking_seconds = time.monotonic() - tick
        with (ROOT / "components.jsonl").open("x") as stream:
            for row in components:
                stream.write(json.dumps(row) + "\n")
        with (ROOT / "pools.jsonl").open("x") as stream:
            for row in pools:
                stream.write(json.dumps(row) + "\n")
        check_time()
        torch.cuda.reset_peak_memory_stats()
        reranker = PortableCrossEncoder(REFERENCE / "r3_checkpoint", device="cuda", seed=1729)
        reranker.tokenizer = LongestFirstPairTokenizer(reranker.tokenizer)
        with (ROOT / "ce_traces.jsonl").open("x") as stream:
            for i, row in enumerate(pools):
                q = row["query_id"]
                for arm in ("rrf", "balanced") if i % 2 == 0 else ("balanced", "rrf"):
                    check_time()
                    pool = row[arm]
                    logits, seconds = reranker.score(
                        queries[q], [texts[d] for d in pool], max_length=384, batch_size=64
                    )
                    fused = selective_fusion(
                        pool, dict(zip(pool, logits.tolist(), strict=True)), 100
                    )
                    stream.write(
                        json.dumps(
                            {
                                "query_id": q,
                                "arm": arm,
                                "logits": logits.tolist(),
                                "ranking": fused,
                                "seconds": seconds,
                            }
                        )
                        + "\n"
                    )
                    stream.flush()
                if (i + 1) % 25 == 0:
                    print(
                        json.dumps(
                            {
                                "completed_queries": i + 1,
                                "total": len(pools),
                                "elapsed_seconds": time.monotonic() - started,
                            }
                        ),
                        flush=True,
                    )
        hardware_ce = device_profile(torch, "cuda")
        del reranker
        gc.collect()
        torch.cuda.empty_cache()
        verify_inputs(plan)
        hashes = {p.name: sha256_file(p) for p in ROOT.iterdir() if p.is_file()}
        write_new(
            ROOT / "terminal.json",
            {
                "state": "finished",
                "commit": source,
                "hashes": hashes,
                "elapsed_seconds": time.monotonic() - started,
                "cache_probe_max_abs_error": error,
                "query_encoding_seconds": query_seconds,
                "candidate_ranking_seconds": ranking_seconds,
                "hardware_encoder": hardware_encoder,
                "hardware_ce": hardware_ce,
                "actual_ce_pairs": len(pools) * 200,
                "gold_opened_before_terminal": False,
            },
        )
    except BaseException as exc:
        write_new(
            ROOT / "failed.json",
            {
                "state": "failed",
                "exception_type": type(exc).__name__,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        raise


def evaluate():
    plan, terminal = read(PLAN), read(ROOT / "terminal.json")
    verify_inputs(plan)
    if terminal["state"] != "finished":
        raise ValueError("only a finished workload can publish metrics")
    execution = read(ROOT / "execution.json")
    if execution["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("execution plan drift")
    for name, digest in terminal["hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("measured trace drift")
    pools, components = rows(ROOT / "pools.jsonl"), rows(ROOT / "components.jsonl")
    if [r["query_id"] for r in pools] != plan["queries"] or [
        r["query_id"] for r in components
    ] != plan["queries"]:
        raise ValueError("candidate query coverage mismatch")
    traces = rows(ROOT / "ce_traces.jsonl")
    by_arm = {(r["query_id"], r["arm"]): r for r in traces}
    if (
        len(traces) != len(plan["queries"]) * 2
        or len(by_arm) != len(traces)
        or set(by_arm) != {(q, a) for q in plan["queries"] for a in ("rrf", "balanced")}
    ):
        raise ValueError("CE arm/query coverage mismatch")
    historical = {
        r["query_id"]: r["rankings"]["fast"][:100] for r in rows(REFERENCE / "predictions.jsonl")
    }
    if (
        sha256_file(REFERENCE / "predictions.jsonl")
        != read(REFERENCE / "summary.json")["predictions_sha256"]
    ):
        raise ValueError("historical reference prediction drift")
    gold = projected_inputs(set(plan["queries"]), labels=True)
    measured, rescue = (
        [],
        {"rescued": 0, "lost_all": 0, "added_positives": 0, "removed_positives": 0},
    )
    old_matches, replaced = 0, []
    for pool, component in zip(pools, components, strict=True):
        q = pool["query_id"]
        expected = reciprocal_rank_fusion(
            [[Hit(d, 0) for d in component[a]] for a in ("sparse", "dense")], 100, 60
        )
        if [h.doc_id for h in expected] != pool["rrf"] or balanced_pool(
            component["sparse"], component["dense"], pool["rrf"]
        ) != pool["balanced"]:
            raise ValueError("label-free pool allocation replay mismatch")
        old_matches += historical[q] == pool["rrf"]
        replaced.append(len(set(pool["balanced"]) - set(pool["rrf"])))
        a, b = set(pool["rrf"]) & gold[q], set(pool["balanced"]) & gold[q]
        rescue["rescued"] += not bool(a) and bool(b)
        rescue["lost_all"] += bool(a) and not bool(b)
        rescue["added_positives"] += len(b - a)
        rescue["removed_positives"] += len(a - b)
        ranks = {
            "sparse": component["sparse"][:100],
            "dense": component["dense"][:100],
            "rrf": pool["rrf"],
            "balanced": pool["balanced"],
        }
        for arm in ("rrf", "balanced"):
            trace = by_arm[q, arm]
            if len(trace["logits"]) != 100:
                raise ValueError("expected exactly100measured CE pairs per arm")
            rank = selective_fusion(
                pool[arm], dict(zip(pool[arm], trace["logits"], strict=True)), 100
            )
            if rank != trace["ranking"]:
                raise ValueError("measured logits/fusion replay mismatch")
            ranks[arm + "_fused"] = rank
        measured.append(
            {
                "query_id": q,
                "quality": {
                    arm: {
                        "ndcg_at_10": ndcg_at_k(rank, gold[q], 10),
                        "recall_at_10": recall_at_k(rank, gold[q], 10),
                        "recall_at_100": recall_at_k(rank, gold[q], 100),
                    }
                    for arm, rank in ranks.items()
                },
            }
        )
    groups = [plan["group_of"][str(q)] for q in plan["queries"]]
    contrasts = {}
    for name, metric, a, b in (
        ("candidate_recall100", "recall_at_100", "balanced", "rrf"),
        ("fused_ndcg10", "ndcg_at_10", "balanced_fused", "rrf_fused"),
    ):
        delta = np.array([r["quality"][a][metric] - r["quality"][b][metric] for r in measured])
        contrasts[name] = {
            "delta": float(delta.mean()),
            "interval_975": grouped_interval_at(delta, groups, 1729, 2000, 0.975),
            "interval_95": grouped_interval_at(delta, groups, 1729, 2000, 0.95),
            "gains_losses_ties": [
                int((delta > 1e-12).sum()),
                int((delta < -1e-12).sum()),
                int((abs(delta) <= 1e-12).sum()),
            ],
        }
    return {
        "scope": plan["scope"],
        "source_commit": terminal["commit"],
        "plan_sha256": sha256_file(PLAN),
        "terminal_sha256": sha256_file(ROOT / "terminal.json"),
        "queries": len(pools),
        "groups": len(set(groups)),
        "primary_family": contrasts,
        "means": {
            arm: {
                m: float(np.mean([r["quality"][arm][m] for r in measured]))
                for m in measured[0]["quality"][arm]
            }
            for arm in measured[0]["quality"]
        },
        "coverage": rescue,
        "mean_replaced_documents": float(np.mean(replaced)),
        "historical_rrf_head100_exact_matches": old_matches,
        "fast_ndcg10_delta_by_construction": 0.0,
        "actual_ce_pairs": terminal["actual_ce_pairs"],
        "runtime": {k: v for k, v in terminal.items() if k not in ("hashes", "commit", "state")},
        "operation_seconds": {
            a: {
                "p50": float(np.median([r["seconds"] for r in traces if r["arm"] == a])),
                "p95": float(np.quantile([r["seconds"] for r in traces if r["arm"] == a], 0.95)),
            }
            for a in ("rrf", "balanced")
        },
        "warning": "Development/incomplete qrels; CE timing is not HTTP latency/native validity.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        write_new(PLAN, make_plan())
        print("NC16 train-only plan prepared")
    elif args.run:
        run()
    else:
        result = evaluate()
        if args.verify:
            if result != read(EXPORT):
                raise ValueError("CPU replay mismatch")
            print("NC16 candidate/source/gold/CE replay passed")
        else:
            write_new(EXPORT, result)
            print(json.dumps(result["primary_family"]))


if __name__ == "__main__":
    main()
