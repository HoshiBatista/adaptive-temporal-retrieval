"""R4: adaptive fast/deep routing over R2b (fast) and R3 (deep) on development data.

The router is fitted on R3's internal-dev outcomes only (train groups out-of-sample for
both fitted models). Budget thresholds come from internal-dev score quantiles. Validation
is scored once. Fast-stage features are recomputed from the frozen R2b checkpoint and the
fused ranking must equal R2b's saved candidates exactly. Test labels are never loaded.
"""

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    REVISION,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25
from temporalproof.routing.adaptive import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    budget_threshold,
    export_router,
    feature_row,
    fit_logistic,
    matrix,
    mixed_quality,
    random_expectation,
    route,
    version_features,
)
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.features import extract_features

STAGE = "R4"
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
FAST, DEEP = "fast_e5_ft_hybrid", "ce_ft"
RULES = ("rule_low_hybrid_margin", "rule_near_duplicate_density", "rule_query_date_count")


class RouterR4Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1729
    device: str = "mps"
    logistic_c: float = Field(1.0, gt=0)
    budgets: tuple[float, ...] = (0.1, 0.25, 0.5)
    primary_budget: float = 0.25
    curve_step: float = Field(0.05, gt=0, lt=1)
    feature_depth: int = Field(100, ge=10)
    bootstrap_samples: int = Field(2000, ge=100)


def rule_scores(rows: Sequence[Mapping[str, float | None]]) -> dict[str, np.ndarray]:
    """Fixed single-feature policies; higher score means route to deep."""
    return {
        "rule_low_hybrid_margin": -np.array([r["hybrid_relative_margin"] for r in rows]),
        "rule_near_duplicate_density": np.array([r["top10_mean_pairwise_jaccard"] for r in rows]),
        "rule_query_date_count": np.array([r["query_explicit_date_count"] for r in rows]),
    }


def policy_outcome(
    fast: np.ndarray,
    deep: np.ndarray,
    seconds: np.ndarray,
    routed: np.ndarray,
    labels: Sequence[str],
    config: RouterR4Config,
) -> dict:
    """Quality and added deep latency of a routing, versus fast and matched random."""
    quality = mixed_quality(fast, deep, routed)
    fraction = float(routed.mean())
    random = random_expectation(fast, deep, fraction)

    def paired(delta: np.ndarray) -> dict:
        return {
            "delta": float(delta.mean()),
            "paired_group_95_interval": grouped_interval(
                delta, labels, config.seed, config.bootstrap_samples
            ),
        }

    return {
        "routed_fraction": fraction,
        "ndcg_at_10": float(quality.mean()),
        "added_deep_ms_per_query": float(1000 * (seconds * routed).mean()),
        "vs_fast": paired(quality - fast),
        "vs_random_same_fraction": paired(quality - random),
        "share_of_all_deep_gain": (
            float((quality - fast).mean() / (deep - fast).mean())
            if abs((deep - fast).mean()) > 1e-12
            else None
        ),
    }


def load_outcomes(path: Path) -> dict[int, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {int(r["query_id"]): r for r in rows}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--r2b-dir", type=Path, required=True)
    parser.add_argument("--r3-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--smoke", action="store_true", help="accept smoke R2b/R3 inputs")
    parser.add_argument("--device", choices=("mps", "cpu"), help="smoke-only device override")
    args = parser.parse_args(argv)
    config = RouterR4Config.model_validate_json(args.config.read_text())
    if args.device and not args.smoke:
        parser.error("--device overrides are for smoke runs; set the device in the config")
    if args.smoke and args.device:
        config = config.model_copy(update={"device": args.device})

    r2b = json.loads((args.r2b_dir / "summary.json").read_text())
    r3 = json.loads((args.r3_dir / "summary.json").read_text())
    if r2b.get("stage") != "R2b" or r3.get("stage") != "R3":
        raise DatasetError("R4 needs R2b and R3 summaries")
    if (r2b.get("smoke") or r3.get("smoke")) and not args.smoke:
        raise DatasetError("R4 refuses smoke inputs outside --smoke")
    candidates_path = args.r2b_dir / "candidates_e5_ft_hybrid.jsonl"
    if r3["first_stage"]["candidates_sha256"] != sha256_file(candidates_path):
        raise DatasetError("R3 reranked different R2b candidates")
    saved = {
        int(r["query_id"]): [int(d) for d in r["ranking"]]
        for r in map(json.loads, candidates_path.read_text().splitlines())
    }
    dev_out = load_outcomes(args.r3_dir / "internal_dev_per_query.jsonl")
    val_out = load_outcomes(args.r3_dir / "validation_per_query.jsonl")

    split_hash = sha256_file(args.split)
    if split_hash != SPLIT_SHA256:
        parser.error("R4 requires the frozen Company Policies split")
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    train_ids, validation_ids = set(split.query_ids("train")), set(split.query_ids("validation"))
    if not set(dev_out) <= train_ids or not set(val_out) <= validation_ids:
        raise DatasetError("R3 outcome partitions do not match the split")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    from temporalproof.retrieval.portable_encoder import PortableE5

    by_id = {r.index: r for r in records}
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_map = {d.global_doc_id: d for d in documents}
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    depth = r2b["config"]["candidate_depth"]
    queries = sorted(dev_out) + sorted(val_out)

    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    lexical = {}
    for q in queries:
        scores = kiwi.scores(by_id[q].query_ko)
        order = np.lexsort((doc_ids, -scores))[:depth]
        lexical[q] = [Hit(int(doc_ids[i]), float(scores[i])) for i in order]
    weights = args.r2b_dir / f"checkpoint_epoch{r2b['selected_epoch']}"
    encoder = PortableE5(weights, device=config.device, seed=r2b["config"]["seed"])
    if encoder.weights_sha256 != r2b["selected_checkpoint_sha256"]:
        raise DatasetError("R2b selected checkpoint checksum mismatch")
    corpus = encoder.encode(
        [d.text for d in documents],
        kind="passage",
        max_length=r2b["config"]["passage_inference_max_length"],
        batch_size=r2b["config"]["inference_batch_size"],
    )
    vectors = encoder.encode(
        [by_id[q].query_ko for q in queries],
        kind="query",
        max_length=r2b["config"]["query_max_length"],
        batch_size=r2b["config"]["inference_batch_size"],
    )
    note("re-encoded corpus and queries with the selected R2b checkpoint")

    rows, mismatches, feature_seconds = {}, [], []
    for q, query_scores in zip(queries, vectors @ corpus.T, strict=True):
        order = np.lexsort((doc_ids, -query_scores))[:depth]
        dense = [Hit(int(doc_ids[i]), float(query_scores[i])) for i in order]
        fused = reciprocal_rank_fusion([lexical[q], dense], depth, r2b["config"]["rrf_offset"])
        if [h.doc_id for h in fused] != saved[q]:
            mismatches.append(q)
        started = time.perf_counter()
        k = config.feature_depth
        base = extract_features(
            by_id[q].query_ko,
            by_id[q].query_insert_time,
            lexical[q][:k],
            dense[:k],
            fused[:k],
            doc_map,
        )
        extra = version_features(by_id[q].query_ko, [doc_map[h.doc_id].text for h in fused[:10]])
        rows[q] = feature_row(base, extra)
        feature_seconds.append(time.perf_counter() - started)
    if mismatches and not args.smoke:
        raise DatasetError(
            f"recomputed fast ranking differs from R2b for {len(mismatches)} queries"
        )
    note(f"fast-ranking parity: {len(queries) - len(mismatches)}/{len(queries)} queries match")

    groups = {}
    for partition in ("train", "validation"):
        groups |= {q: f"{partition}:{min(g)}" for g in split.groups[partition] for q in g}

    def arrays(outcomes: Mapping[int, dict]):
        ids = sorted(outcomes)
        fast = np.array([outcomes[q][FAST]["ndcg_at_10"] for q in ids])
        deep = np.array([outcomes[q][DEEP]["ndcg_at_10"] for q in ids])
        seconds = np.array([outcomes[q]["deep_rerank_seconds"] for q in ids])
        return ids, fast, deep, seconds, matrix([rows[q] for q in ids])

    dev_ids, dev_fast, dev_deep, _, dev_x = arrays(dev_out)
    val_ids, val_fast, val_deep, val_seconds, val_x = arrays(val_out)
    model = fit_logistic(dev_x, dev_deep - dev_fast, c=config.logistic_c, seed=config.seed)
    scores = {
        "learned_logistic": (model.predict_proba(dev_x)[:, 1], model.predict_proba(val_x)[:, 1])
    }
    dev_rules = rule_scores([rows[q] for q in dev_ids])
    val_rules = rule_scores([rows[q] for q in val_ids])
    scores |= {name: (dev_rules[name], val_rules[name]) for name in RULES}
    labels = [groups[q] for q in val_ids]

    policies = {}
    for name, (dev_score, val_score) in scores.items():
        policies[name] = {
            str(b): policy_outcome(
                val_fast,
                val_deep,
                val_seconds,
                route(val_score, budget_threshold(dev_score, b)),
                labels,
                config,
            )
            for b in config.budgets
        }
    curve = []
    for b in np.arange(config.curve_step, 1, config.curve_step):
        routed = route(
            scores["learned_logistic"][1], budget_threshold(scores["learned_logistic"][0], b)
        )
        quality = mixed_quality(val_fast, val_deep, routed)
        curve.append(
            {
                "dev_budget": round(float(b), 6),
                "routed_fraction": float(routed.mean()),
                "ndcg_at_10": float(quality.mean()),
                "added_deep_ms_per_query": float(1000 * (val_seconds * routed).mean()),
            }
        )
    oracle = val_deep > val_fast + 1e-12
    reference = {
        "fast": {"ndcg_at_10": float(val_fast.mean()), "routed_fraction": 0.0},
        "all_deep": {
            "ndcg_at_10": float(val_deep.mean()),
            "routed_fraction": 1.0,
            "added_deep_ms_per_query": float(1000 * val_seconds.mean()),
        },
        "oracle_descriptive_only": {
            "ndcg_at_10": float(mixed_quality(val_fast, val_deep, oracle).mean()),
            "routed_fraction": float(oracle.mean()),
        },
        "validation_gain_counts": [
            int((val_deep > val_fast + 1e-12).sum()),
            int((val_deep < val_fast - 1e-12).sum()),
            int((np.abs(val_deep - val_fast) <= 1e-12).sum()),
        ],
    }
    logistic = model.named_steps["logisticregression"]
    imputer = model.named_steps["simpleimputer"]
    names = list(FEATURE_NAMES) + [
        f"missing:{FEATURE_NAMES[i]}" for i in imputer.indicator_.features_
    ]
    primary = policies["learned_logistic"][str(config.primary_budget)]
    summary = {
        "stage": STAGE,
        "smoke": args.smoke,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": split_hash,
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "inputs": {
            "r2b_summary_sha256": sha256_file(args.r2b_dir / "summary.json"),
            "r3_summary_sha256": sha256_file(args.r3_dir / "summary.json"),
            "r2b_candidates_sha256": sha256_file(candidates_path),
            "r2b_selected_checkpoint_sha256": r2b["selected_checkpoint_sha256"],
        },
        "feature_version": FEATURE_VERSION,
        "feature_names": names,
        "fit_set": "R3 internal dev (train groups out-of-sample for both fitted models)",
        "fit_query_count": len(dev_ids),
        "fit_improved_queries": int((dev_deep > dev_fast + 1e-12).sum()),
        "validation_query_count": len(val_ids),
        "fast_ranking_parity": {
            "queries": len(queries),
            "mismatched": len(mismatches),
            "strict": not args.smoke,
        },
        "logistic_coefficients": dict(zip(names, logistic.coef_[0].tolist(), strict=True)),
        "router_feature_ms_per_query": {
            "mean": float(1000 * np.mean(feature_seconds)),
            "p95": float(1000 * np.percentile(feature_seconds, 95)),
        },
        "reference": reference,
        "policies": policies,
        "learned_curve": curve,
        "primary_contrast": f"learned_logistic at budget {config.primary_budget} minus random "
        "routing at the same achieved fraction, validation nDCG@10",
        "primary": primary["vs_random_same_fraction"],
        "test_partition_analyzed": False,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    learned_dev = scores["learned_logistic"][0]
    thresholds = {str(b): budget_threshold(learned_dev, b) for b in config.budgets}
    with (args.output_dir / "router_model.json").open("x", encoding="utf-8") as stream:
        json.dump(export_router(model, thresholds), stream, indent=2, sort_keys=True)
        stream.write("\n")
    with (args.output_dir / "per_query.jsonl").open("x") as stream:
        for part, ids, column in (("internal_dev", dev_ids, 0), ("validation", val_ids, 1)):
            for i, q in enumerate(ids):
                row = {
                    "partition": part,
                    "query_id": q,
                    "features": rows[q],
                    "policy_scores": {n: float(v[column][i]) for n, v in scores.items()},
                }
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    note(json.dumps(summary["primary"]))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
