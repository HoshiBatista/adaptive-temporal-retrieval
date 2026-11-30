"""VAR-CE: cross-encoder reranking restricted to near-duplicate version families.

The fast path (frozen R2b candidates) fixes the order *between* families. Inside each
family that touches the top-k and has at least two members within the family depth, the
frozen R3 cross-encoder reorders the members among the rank positions the family already
occupies. Everything else keeps the fast-path order. The config is frozen before scoring.
"""

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.retrieval.version_families import (
    families_from_pairs,
    pair_similarities,
    reorder_within_families,
)
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.training.contrastive import internal_dev_groups

STAGE = "VAR-CE"


class VarCeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tau: float = Field(gt=0, le=1)
    family_depth: int = Field(ge=2)
    touch_top: int = Field(ge=1)
    min_family_size: int = Field(ge=2)
    r2b_run: str
    r3_run: str
    device: str
    seed: int
    bootstrap_samples: int = Field(ge=100)
    # Within-family fusion weights for z(CE); 1.0 is pure CE (the v1 behaviour).
    alphas: tuple[float, ...] = (1.0,)


def fused_scores(
    ranking: Sequence[int],
    labels: Sequence[int],
    ce: dict[int, float],
    alpha: float,
) -> dict[int, float]:
    """alpha*z(CE) + (1-alpha)*z(-fast rank), standardized within each scored family."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    rank = {d: i for i, d in enumerate(ranking)}
    by_family: dict[int, list[int]] = {}
    for d in ce:
        by_family.setdefault(labels[rank[d]], []).append(d)

    def z(values: np.ndarray) -> np.ndarray:
        spread = values.std()
        return (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)

    out: dict[int, float] = {}
    for members in by_family.values():
        ce_z = z(np.array([ce[d] for d in members]))
        fast_z = z(-np.array([rank[d] for d in members], dtype=np.float64))
        out |= dict(zip(members, (alpha * ce_z + (1 - alpha) * fast_z).tolist(), strict=True))
    return out


def families_to_score(labels: Sequence[int], touch_top: int, min_size: int) -> set[int]:
    """Families with a member in the top-k and enough members inside the family depth."""
    sizes: dict[int, int] = {}
    for label in labels:
        sizes[label] = sizes.get(label, 0) + 1
    return {lab for lab in labels[:touch_top] if sizes[lab] >= min_size}


def family_rerank(
    ranking: Sequence[int],
    labels: Sequence[int],
    selected: set[int],
    scores: dict[int, float],
) -> list[int]:
    """Reorder only selected families by score (ties keep fast order)."""
    rank = {d: i for i, d in enumerate(ranking)}

    def key(d: int) -> tuple:
        if d in scores:
            return (-scores[d], rank[d])
        return (0.0, rank[d])

    if any(labels[rank[d]] not in selected for d in scores):
        raise ValueError("scores may only cover members of selected families")
    return reorder_within_families(ranking, labels, key)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--partition", choices=("internal_dev", "validation"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--query-limit", type=int, help="optional smoke limit")
    args = parser.parse_args(argv)
    config = VarCeConfig.model_validate_json(args.config.read_text())
    r2b = json.loads((Path(config.r2b_run) / "summary.json").read_text())
    r3 = json.loads((Path(config.r3_run) / "summary.json").read_text())
    if r2b.get("smoke") or r3.get("smoke"):
        raise DatasetError("VAR-CE needs completed non-smoke R2b and R3 runs")
    candidates_path = Path(config.r2b_run) / "candidates_e5_ft_hybrid.jsonl"
    if r3["first_stage"]["candidates_sha256"] != sha256_file(candidates_path):
        raise DatasetError("R3 was trained against different R2b candidates")
    candidates = {
        int(r["query_id"]): [int(d) for d in r["ranking"]]
        for r in map(json.loads, candidates_path.read_text().splitlines())
    }
    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    by_id = {r.index: r for r in records}
    if args.partition == "internal_dev":
        dev = internal_dev_groups(split.groups["train"], r2b["config"]["seed"], 10)
        ids = sorted(q for q in split.query_ids("train") if q in dev)
        groups = {q: f"train:{min(g)}" for g in split.groups["train"] for q in g}
    else:
        ids = split.query_ids("validation")
        groups = {q: f"validation:{min(g)}" for g in split.groups["validation"] for q in g}
    if args.query_limit:
        ids = ids[: args.query_limit]
    if not set(ids) <= set(candidates):
        raise DatasetError("R2b candidates do not cover this partition")

    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    epoch = r3["selected_epoch"]
    expected = next(e["checkpoint_sha256"] for e in r3["epochs"] if e["epoch"] == epoch)
    model = PortableCrossEncoder(
        Path(config.r3_run) / f"checkpoint_epoch{epoch}", device=config.device, seed=config.seed
    )
    if model.weights_sha256 != expected:
        raise DatasetError("R3 checkpoint checksum mismatch")
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    pair_max = r3["config"]["pair_max_length"]
    batch = r3["config"]["inference_batch_size"]

    # All rankings first; labels are read only after the loop.
    reranked = {alpha: {} for alpha in config.alphas}
    pairs_scored, seconds = {}, {}
    for q in ids:
        ranking = candidates[q][: config.family_depth]
        started = time.perf_counter()
        labels = families_from_pairs(
            len(ranking), pair_similarities([char_trigrams(texts[d]) for d in ranking]), config.tau
        )
        selected = families_to_score(labels, config.touch_top, config.min_family_size)
        members = [d for d, lab in zip(ranking, labels, strict=True) if lab in selected]
        values, _ = model.score(
            by_id[q].query_ko, [texts[d] for d in members], max_length=pair_max, batch_size=batch
        )
        ce = dict(zip(members, values.tolist(), strict=True))
        for alpha in config.alphas:
            scores = fused_scores(ranking, labels, ce, alpha)
            reranked[alpha][q] = (
                family_rerank(ranking, labels, selected, scores)
                + candidates[q][config.family_depth :]
            )
        seconds[q] = time.perf_counter() - started
        pairs_scored[q] = len(members)

    rows = []
    for q in ids:
        gold = set(by_id[q].gold_docs_final_global)
        rows.append(
            {
                "query_id": q,
                "fast": {
                    "ndcg_at_10": ndcg_at_k(candidates[q], gold, 10),
                    "recall_at_10": recall_at_k(candidates[q], gold, 10),
                },
                **{
                    f"var_ce_a{alpha}": {
                        "ndcg_at_10": ndcg_at_k(reranked[alpha][q], gold, 10),
                        "recall_at_10": recall_at_k(reranked[alpha][q], gold, 10),
                    }
                    for alpha in config.alphas
                },
                "pairs_scored": pairs_scored[q],
                "seconds": seconds[q],
            }
        )
    labels_g = [groups[r["query_id"]] for r in rows]
    result = {}
    for alpha in config.alphas:
        arm = f"var_ce_a{alpha}"
        result[arm] = {}
        for metric in ("ndcg_at_10", "recall_at_10"):
            fast = np.array([r["fast"][metric] for r in rows])
            var = np.array([r[arm][metric] for r in rows])
            result[arm][metric] = {
                "fast": float(fast.mean()),
                "var_ce": float(var.mean()),
                "delta": float((var - fast).mean()),
                "interval_95": grouped_interval(
                    var - fast, labels_g, config.seed, config.bootstrap_samples
                ),
                "gains_regressions_unchanged": [
                    int((var - fast > 1e-12).sum()),
                    int((var - fast < -1e-12).sum()),
                    int((np.abs(var - fast) <= 1e-12).sum()),
                ],
            }
    # Pre-declared rule: highest mean nDCG@10; ties go to the smaller alpha (closer to fast).
    selected_alpha = max(
        config.alphas, key=lambda a: (round(result[f"var_ce_a{a}"]["ndcg_at_10"]["var_ce"], 12), -a)
    )
    pairs = np.array([r["pairs_scored"] for r in rows])
    summary = {
        "stage": STAGE,
        "partition": args.partition,
        "query_count": len(rows),
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "r3_checkpoint_sha256": expected,
        "r2b_candidates_sha256": sha256_file(candidates_path),
        "result": result,
        "selected_alpha": selected_alpha,
        "alpha_selection": "max mean nDCG@10 on this partition; ties -> smaller alpha",
        "pairs_scored": {
            "mean": float(pairs.mean()),
            "median": float(np.median(pairs)),
            "queries_with_no_family_scored": int((pairs == 0).sum()),
            "full_rerank_pairs": 100,
        },
        "seconds_per_query": {
            "mean": float(np.mean(list(seconds.values()))),
            "device": config.device,
        },
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    with (args.output_dir / "per_query.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({a: v["ndcg_at_10"]["delta"] for a, v in result.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
