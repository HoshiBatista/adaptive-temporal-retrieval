"""T1: frozen cross-domain transfer of the R2b/R3/R4 artifacts (see t1_transfer_protocol.md).

Every model, depth and threshold is loaded from completed Company Policies runs and checked
by SHA-256; nothing is fitted or tuned on the transfer domains. Each domain uses its own
corpus and all of its queries. Metrics are computed after all rankings of a domain exist.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from temporalproof.data.domains import TRANSFER_DOMAINS, load_domain_records_with_report
from temporalproof.data.source import ARCHIVE_SHA256, DEFAULT_ARCHIVE, REVISION, sha256_file
from temporalproof.data.splits import build_groups
from temporalproof.data.timelyqa import DatasetError, QueryRecord
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.dense_finetune import metrics
from temporalproof.evaluation.rerank_finetune import latency_summary, pool_ndcg
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import TOKENIZER_VERSION, KiwiTokenizer, TokenizedBM25
from temporalproof.routing.adaptive import (
    feature_row,
    matrix,
    mixed_quality,
    random_expectation,
    score_router,
    version_features,
)
from temporalproof.routing.features import extract_features
from temporalproof.training.listwise import rerank

STAGE = "T1"
FAMILIES = {
    "P1_dense_finetuning": ("e5_ft_hybrid", "e5_zero_shot_hybrid"),
    "P2_deep_rerank": ("ce_ft", "e5_ft_hybrid"),
    "P3_router": ("router", "random_same_fraction"),
}


class TransferConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1729
    device: str = "mps"
    domains: tuple[str, ...] = TRANSFER_DOMAINS
    r2b_run: str
    r3_run: str
    r4_run: str
    rerank_depth: int = Field(100, ge=1)
    ce_zero_shot_sample_per_domain: int = Field(500, ge=1)
    router_budget: float = 0.25
    bootstrap_samples: int = Field(2000, ge=100)
    family_alpha: float = Field(0.05, gt=0, lt=1)
    family_size: int = Field(3, ge=1)
    grouping: str


def grouped_interval_at(
    values: Sequence[float], groups: Sequence[str], seed: int, samples: int, level: float
) -> list[float]:
    """Percentile group-bootstrap interval at an arbitrary confidence level."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) != len(groups) or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("invalid paired group values")
    unique = sorted(set(groups))
    positions = np.array([{g: i for i, g in enumerate(unique)}[g] for g in groups])
    sums = np.bincount(positions, weights=values)
    counts = np.bincount(positions)
    draws = np.random.default_rng(seed).integers(len(unique), size=(samples, len(unique)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1 - level) / 2
    return np.quantile(means, [tail, 1 - tail]).tolist()


def paired(
    candidate: np.ndarray, control: np.ndarray, labels: Sequence[str], config: TransferConfig
) -> dict:
    delta = candidate - control
    adjusted = 1 - config.family_alpha / config.family_size
    lower_adjusted, upper_adjusted = grouped_interval_at(
        delta, labels, config.seed, config.bootstrap_samples, adjusted
    )
    return {
        "candidate": float(candidate.mean()),
        "control": float(control.mean()),
        "delta": float(delta.mean()),
        "interval_95": grouped_interval_at(
            delta, labels, config.seed, config.bootstrap_samples, 0.95
        ),
        f"interval_{adjusted:.4f}": [lower_adjusted, upper_adjusted],
        "family_positive": bool(lower_adjusted > 0),
        "gains_regressions_unchanged": [
            int((delta > 1e-12).sum()),
            int((delta < -1e-12).sum()),
            int((np.abs(delta) <= 1e-12).sum()),
        ],
    }


def query_groups(records: Sequence[QueryRecord], domain: str) -> dict[int, str]:
    groups, _ = build_groups(records)
    return {q: f"{domain}:{min(g)}" for g in groups for q in g}


def zero_shot_sample(ids: Sequence[int], domain: str, size: int, seed: int) -> list[int]:
    key = lambda q: (hashlib.sha256(f"{seed}:t1-ce-zs:{domain}:{q}".encode()).digest(), q)  # noqa: E731
    return sorted(sorted(ids, key=key)[:size])


def frozen_inputs(config: TransferConfig, allow_smoke: bool) -> dict:
    r2b_dir, r3_dir, r4_dir = Path(config.r2b_run), Path(config.r3_run), Path(config.r4_run)
    r2b = json.loads((r2b_dir / "summary.json").read_text())
    r3 = json.loads((r3_dir / "summary.json").read_text())
    r4 = json.loads((r4_dir / "summary.json").read_text())
    if [r2b.get("stage"), r3.get("stage"), r4.get("stage")] != ["R2b", "R3", "R4"]:
        raise DatasetError("T1 needs completed R2b, R3 and R4 runs")
    if not allow_smoke and (r2b.get("smoke") or r3.get("smoke") or r4.get("smoke")):
        raise DatasetError("T1 refuses smoke inputs outside --smoke")
    candidates = r2b_dir / "candidates_e5_ft_hybrid.jsonl"
    if r3["first_stage"]["candidates_sha256"] != sha256_file(candidates):
        raise DatasetError("R3 was not trained/evaluated on this R2b run")
    if r4["inputs"]["r2b_candidates_sha256"] != sha256_file(candidates):
        raise DatasetError("R4 was not fitted on this R2b run")
    r3_epoch = r3["selected_epoch"]
    r3_sha = next(e["checkpoint_sha256"] for e in r3["epochs"] if e["epoch"] == r3_epoch)
    router = json.loads((r4_dir / "router_model.json").read_text())
    if r3["config"]["rerank_depth"] != config.rerank_depth:
        raise DatasetError("T1 rerank depth differs from R3")
    return {
        "r2b": r2b,
        "r2b_checkpoint": r2b_dir / f"checkpoint_epoch{r2b['selected_epoch']}",
        "r2b_checkpoint_sha256": r2b["selected_checkpoint_sha256"],
        "r3": r3,
        "r3_checkpoint": r3_dir / f"checkpoint_epoch{r3_epoch}",
        "r3_checkpoint_sha256": r3_sha,
        "router": router,
        "router_threshold": router["budget_thresholds"][str(config.router_budget)],
        "hashes": {
            "r2b_summary": sha256_file(r2b_dir / "summary.json"),
            "r3_summary": sha256_file(r3_dir / "summary.json"),
            "r4_summary": sha256_file(r4_dir / "summary.json"),
            "router_model": sha256_file(r4_dir / "router_model.json"),
        },
    }


def evaluate_domain(
    domain: str,
    records: Sequence[QueryRecord],
    inputs: Mapping,
    config: TransferConfig,
    note,
    query_ids: Sequence[int] | None = None,
    groups: Mapping[int, str] | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate one corpus. By default every record is a query (T1); the final test passes
    its frozen query IDs and split groups while keeping the full corpus."""
    import torch

    from temporalproof.retrieval.portable_encoder import PortableE5
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    r2b = inputs["r2b"]["config"]
    depth = r2b["candidate_depth"]
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    doc_map = {d.global_doc_id: d for d in documents}
    by_id = {r.index: r for r in records}
    ids = sorted(by_id) if query_ids is None else sorted(query_ids)
    if not set(ids) <= set(by_id) or len(set(ids)) != len(ids):
        raise DatasetError("query IDs must be unique records of this corpus")
    timings: dict[str, float] = {}

    def ranked(scores: np.ndarray) -> list[Hit]:
        order = np.lexsort((doc_ids, -scores))[:depth]
        return [Hit(int(doc_ids[i]), float(scores[i])) for i in order]

    started = time.perf_counter()
    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    lexical = {q: ranked(kiwi.scores(by_id[q].query_ko)) for q in ids}
    timings["kiwi_index_and_search_seconds"] = time.perf_counter() - started
    note(f"{domain}: Kiwi BM25 in {timings['kiwi_index_and_search_seconds']:.1f}s")

    dense: dict[str, dict[int, list[Hit]]] = {}
    truncated = {}
    for name, weights in (("e5_zero_shot", None), ("e5_ft", inputs["r2b_checkpoint"])):
        started = time.perf_counter()
        encoder = (
            PortableE5(weights, device=config.device, seed=config.seed)
            if weights
            else PortableE5(device=config.device, seed=config.seed)
        )
        if weights and encoder.weights_sha256 != inputs["r2b_checkpoint_sha256"]:
            raise DatasetError("R2b checkpoint checksum mismatch")
        corpus = encoder.encode(
            [d.text for d in documents],
            kind="passage",
            max_length=r2b["passage_inference_max_length"],
            batch_size=r2b["inference_batch_size"],
        )
        vectors = encoder.encode(
            [by_id[q].query_ko for q in ids],
            kind="query",
            max_length=r2b["query_max_length"],
            batch_size=r2b["inference_batch_size"],
        )
        dense[name] = {q: ranked(row) for q, row in zip(ids, vectors @ corpus.T, strict=True)}
        truncated[name] = encoder.truncated_inputs
        encoder.release_cache()
        del encoder
        timings[f"{name}_encode_and_search_seconds"] = time.perf_counter() - started
        note(f"{domain}: {name} in {timings[f'{name}_encode_and_search_seconds']:.1f}s")

    fused = {
        name: {
            q: reciprocal_rank_fusion([lexical[q], dense[name][q]], depth, r2b["rrf_offset"])
            for q in ids
        }
        for name in dense
    }
    fast = {q: [h.doc_id for h in fused["e5_ft"][q]] for q in ids}

    k = inputs["r4_feature_depth"]
    rows = []
    for q in ids:
        base = extract_features(
            by_id[q].query_ko,
            by_id[q].query_insert_time,
            lexical[q][:k],
            dense["e5_ft"][q][:k],
            fused["e5_ft"][q][:k],
            doc_map,
        )
        extra = version_features(
            by_id[q].query_ko, [doc_map[h.doc_id].text for h in fused["e5_ft"][q][:10]]
        )
        rows.append(feature_row(base, extra))
    router_scores = score_router(inputs["router"], matrix(rows))
    routed = router_scores > inputs["router_threshold"]

    def cross_encode(weights, expected, query_ids):
        model = (
            PortableCrossEncoder(weights, device=config.device, seed=config.seed)
            if weights
            else PortableCrossEncoder(device=config.device, seed=config.seed)
        )
        if weights and model.weights_sha256 != expected:
            raise DatasetError("R3 checkpoint checksum mismatch")
        out, pools, seconds = {}, {}, {}
        for q in query_ids:
            head = fast[q][: config.rerank_depth]
            values, elapsed = model.score(
                by_id[q].query_ko,
                [doc_map[d].text for d in head],
                max_length=inputs["r3"]["config"]["pair_max_length"],
                batch_size=inputs["r3"]["config"]["inference_batch_size"],
            )
            out[q], seconds[q] = rerank(fast[q], values.tolist(), config.rerank_depth), elapsed
            local, _ = model.score(
                by_id[q].query_ko,
                [d.text for d in by_id[q].docs_ko],
                max_length=inputs["r3"]["config"]["pair_max_length"],
                batch_size=inputs["r3"]["config"]["inference_batch_size"],
            )
            pools[q] = pool_ndcg(by_id[q], local.tolist())
        model.release_cache()
        return out, pools, seconds, model.truncated_pairs

    started = time.perf_counter()
    ce_ft, ft_pools, ft_seconds, ft_truncated = cross_encode(
        inputs["r3_checkpoint"], inputs["r3_checkpoint_sha256"], ids
    )
    timings["ce_ft_seconds"] = time.perf_counter() - started
    note(f"{domain}: fine-tuned CE in {timings['ce_ft_seconds']:.1f}s")
    sample = zero_shot_sample(ids, domain, config.ce_zero_shot_sample_per_domain, config.seed)
    started = time.perf_counter()
    ce_zs, zs_pools, _, _ = cross_encode(None, None, sample)
    timings["ce_zero_shot_sample_seconds"] = time.perf_counter() - started
    if config.device == "mps":
        torch.mps.empty_cache()

    # All rankings exist; qrels enter only from here on.
    relevant = {q: set(by_id[q].gold_docs_final_global) for q in ids}
    groups = query_groups(records, domain) if groups is None else dict(groups)
    if not set(ids) <= set(groups):
        raise DatasetError("every query needs a bootstrap group")
    arms = {
        "kiwi_bm25": {q: [h.doc_id for h in lexical[q]] for q in ids},
        "e5_zero_shot_dense": {q: [h.doc_id for h in dense["e5_zero_shot"][q]] for q in ids},
        "e5_zero_shot_hybrid": {q: [h.doc_id for h in fused["e5_zero_shot"][q]] for q in ids},
        "e5_ft_dense": {q: [h.doc_id for h in dense["e5_ft"][q]] for q in ids},
        "e5_ft_hybrid": fast,
        "ce_ft": ce_ft,
    }
    per_query = []
    for i, q in enumerate(ids):
        row = {"query_id": q, "category": by_id[q].category, "routed": bool(routed[i])}
        row |= {arm: metrics(lists[q], relevant[q]) for arm, lists in arms.items()}
        row["router_score"] = float(router_scores[i])
        row["deep_rerank_seconds"] = ft_seconds[q]
        row["pool_ce_ft"] = ft_pools[q]
        if q in ce_zs:
            row["ce_zero_shot"] = metrics(ce_zs[q], relevant[q])
            row["pool_ce_zero_shot"] = zs_pools[q]
        per_query.append(row)

    labels = [groups[q] for q in ids]

    def column(arm: str, metric: str = "ndcg_at_10") -> np.ndarray:
        return np.array([r[arm][metric] for r in per_query])

    fast_q, deep_q = column("e5_ft_hybrid"), column("ce_ft")
    fraction = float(routed.mean())
    router_q = mixed_quality(fast_q, deep_q, routed)
    random_q = random_expectation(fast_q, deep_q, fraction)
    families = {
        "P1_dense_finetuning": paired(
            column("e5_ft_hybrid"), column("e5_zero_shot_hybrid"), labels, config
        ),
        "P2_deep_rerank": paired(deep_q, fast_q, labels, config),
        "P3_router": paired(router_q, random_q, labels, config),
    }
    families["P3_router"]["routed_fraction"] = fraction
    families["P3_router"]["added_deep_ms_per_query"] = float(
        1000 * np.mean([ft_seconds[q] * r for q, r in zip(ids, routed, strict=True)])
    )
    sample_rows = [r for r in per_query if "ce_zero_shot" in r]
    sample_labels = [groups[r["query_id"]] for r in sample_rows]
    secondary = {
        "ce_zero_shot_vs_fast_on_sample": paired(
            np.array([r["ce_zero_shot"]["ndcg_at_10"] for r in sample_rows]),
            np.array([r["e5_ft_hybrid"]["ndcg_at_10"] for r in sample_rows]),
            sample_labels,
            config,
        ),
        "e5_ft_hybrid_vs_kiwi": paired(column("e5_ft_hybrid"), column("kiwi_bm25"), labels, config),
        "recall_at_100_ft_vs_zero_shot_hybrid": paired(
            column("e5_ft_hybrid", "recall_at_100"),
            column("e5_zero_shot_hybrid", "recall_at_100"),
            labels,
            config,
        ),
        "pool_version_selection_ft_ndcg": float(
            np.mean([r["pool_ce_ft"]["pool_ndcg_at_10"] for r in per_query])
        ),
    }
    means = {arm: {m: float(column(arm, m).mean()) for m in per_query[0][arm]} for arm in arms}
    return {
        "query_count": len(ids),
        "group_count": len(set(labels)),
        "corpus_passages": len(documents),
        "means": means,
        "families": families,
        "secondary": secondary,
        "reference": {
            "all_deep_ndcg_at_10": float(deep_q.mean()),
            "fast_ndcg_at_10": float(fast_q.mean()),
            "oracle_descriptive_only": float(
                mixed_quality(fast_q, deep_q, deep_q > fast_q + 1e-12).mean()
            ),
        },
        "deep_rerank_latency": latency_summary(list(ft_seconds.values())),
        "truncated_inputs": {**truncated, "ce_ft_pairs": ft_truncated},
        "timings": timings,
        "ce_zero_shot_sample_size": len(sample),
    }, per_query


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--smoke", action="store_true", help="smoke inputs and a tiny subset")
    parser.add_argument("--smoke-r2b", type=str)
    parser.add_argument("--smoke-r3", type=str)
    parser.add_argument("--smoke-r4", type=str)
    parser.add_argument("--device", choices=("mps", "cpu"), help="smoke-only device override")
    parser.add_argument("--smoke-records", type=int, default=60, help="smoke corpus records")
    args = parser.parse_args(argv)
    config = TransferConfig.model_validate_json(args.config.read_text())
    if not args.smoke and (args.device or args.smoke_r2b or args.smoke_r3 or args.smoke_r4):
        parser.error("overrides are only allowed with --smoke")
    if args.smoke:
        update = {"domains": config.domains[:1], "ce_zero_shot_sample_per_domain": 10}
        update |= {
            k: v
            for k, v in (
                ("device", args.device),
                ("r2b_run", args.smoke_r2b),
                ("r3_run", args.smoke_r3),
                ("r4_run", args.smoke_r4),
            )
            if v
        }
        config = config.model_copy(update=update)
    inputs = frozen_inputs(config, allow_smoke=args.smoke)
    r4 = json.loads((Path(config.r4_run) / "summary.json").read_text())
    inputs["r4_feature_depth"] = r4["config"]["feature_depth"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    results, adapters = {}, {}
    for domain in config.domains:
        records, adapters[domain] = load_domain_records_with_report(args.archive, domain)
        if args.smoke:
            records = sorted(records, key=lambda r: r.index)[: args.smoke_records]
        result, per_query = evaluate_domain(domain, records, inputs, config, note)
        results[domain] = result
        with (args.output_dir / f"{domain}_per_query.jsonl").open("x") as stream:
            for row in per_query:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        note(f"{domain}: " + json.dumps({k: v["delta"] for k, v in result["families"].items()}))

    summary = {
        "stage": STAGE,
        "smoke": args.smoke,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "protocol_sha256": sha256_file(Path("docs/t1_transfer_protocol.md")),
        "inputs": {
            **inputs["hashes"],
            "r2b_checkpoint_sha256": inputs["r2b_checkpoint_sha256"],
            "r3_checkpoint_sha256": inputs["r3_checkpoint_sha256"],
            "router_threshold": inputs["router_threshold"],
        },
        "lexical_arm": TOKENIZER_VERSION,
        "adapters": adapters,
        "fitting_on_transfer_domains": False,
        "company_test_partition_analyzed": False,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "results": results,
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
