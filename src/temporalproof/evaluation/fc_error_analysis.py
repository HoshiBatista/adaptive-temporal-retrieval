"""FC-E1: descriptive CPU replay of saved FC rankings; no models, fitting or new inference."""

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass
from pathlib import Path

from temporalproof.data.source import DEFAULT_ARCHIVE, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT
from temporalproof.evaluation.category_slices import canonical_category
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k

ARMS = ("e5_zero_shot_hybrid", "fast", "var_ce", "global_fused")
JOBS = ("test", "validation", "transfer_university", "transfer_terms_of_service", "transfer_law")
BUCKETS = (
    "no_judged_positive_in_head",
    "judged_positive_only_below_10",
    "judged_positive_in_top10",
)
EPSILON = 1e-12
PROTOCOL = Path("docs/fc_error_analysis_protocol.md")


@dataclass(frozen=True)
class Diagnostic:
    query_id: int
    category: str
    bucket: str
    fast: float
    global_fused: float
    delta: float
    pool_ceiling: float
    fast_positive_top10: int
    global_positive_top10: int
    fast_first_positive: int | None
    global_first_positive: int | None
    changed_top10: bool


def pool_ceiling(positive_count: int, total_gold: int) -> float:
    """Gold sorting of this candidate pool; normalize by ALL gold, not just pool hits."""

    def dcg(n):
        return math.fsum(1 / math.log2(i + 2) for i in range(min(n, 10)))

    return dcg(positive_count) / dcg(total_gold) if total_gold else 0.0


def first_positive(ranking: Sequence[int], gold: Set[int]) -> int | None:
    return next((i + 1 for i, d in enumerate(ranking) if d in gold), None)


def aggregate(rows: Sequence[Diagnostic], total: int) -> dict:
    n = len(rows)
    if not n:
        return {"queries": 0}
    mean = lambda values: math.fsum(values) / n  # noqa: E731
    return {
        "queries": n,
        "fast": mean(r.fast for r in rows),
        "global_fused": mean(r.global_fused for r in rows),
        "delta": mean(r.delta for r in rows),
        "gains_regressions_unchanged": [
            sum(r.delta > EPSILON for r in rows),
            sum(r.delta < -EPSILON for r in rows),
            sum(abs(r.delta) <= EPSILON for r in rows),
        ],
        "gain_contribution_to_overall_mean": math.fsum(r.delta for r in rows if r.delta > EPSILON)
        / total,
        "loss_contribution_to_overall_mean": math.fsum(r.delta for r in rows if r.delta < -EPSILON)
        / total,
        "contribution_to_overall_mean": math.fsum(r.delta for r in rows) / total,
        "pool_ceiling": mean(r.pool_ceiling for r in rows),
        "remaining_global_gap_to_pool_ceiling": mean(r.pool_ceiling - r.global_fused for r in rows),
        "recovered_zero_ndcg": sum(r.fast == 0 and r.global_fused > 0 for r in rows),
        "lost_all_top10_judged_positives": sum(r.fast > 0 and r.global_fused == 0 for r in rows),
        "top10_positive_count_increased": sum(
            r.global_positive_top10 > r.fast_positive_top10 for r in rows
        ),
        "top10_positive_count_decreased": sum(
            r.global_positive_top10 < r.fast_positive_top10 for r in rows
        ),
        "first_positive_promoted": sum(
            r.global_first_positive < r.fast_first_positive
            for r in rows
            if r.global_first_positive is not None and r.fast_first_positive is not None
        ),
        "first_positive_demoted": sum(
            r.global_first_positive > r.fast_first_positive
            for r in rows
            if r.global_first_positive is not None and r.fast_first_positive is not None
        ),
        "changed_top10": sum(r.changed_top10 for r in rows),
    }


def analyze(
    predictions: Sequence[dict], gold: Mapping[int, Set[int]], categories: Mapping[int, str]
) -> dict:
    ids = [row["query_id"] for row in predictions]
    if len(set(ids)) != len(ids) or set(ids) != set(gold) or set(gold) != set(categories):
        raise ValueError("prediction coverage/uniqueness mismatch")
    diagnostics = []
    arm_scores = {arm: [] for arm in ARMS}
    for row in predictions:
        q = row["query_id"]
        for arm in ARMS:
            ranking = row[arm]
            if len(ranking) != 100 or len(set(ranking)) != 100:
                raise ValueError("FC requires unique head100 rankings")
            arm_scores[arm].append(
                {
                    "ndcg_at_10": ndcg_at_k(ranking, gold[q], 10),
                    "recall_at_10": recall_at_k(ranking, gold[q], 10),
                    "recall_at_100": recall_at_k(ranking, gold[q], 100),
                }
            )
        fast, global_rank = row["fast"], row["global_fused"]
        if set(fast) != set(global_rank) or set(fast) != set(row["var_ce"]):
            raise ValueError("fused arms changed the candidate pool")
        in_head, in_top10 = len(set(fast) & gold[q]), len(set(fast[:10]) & gold[q])
        bucket = BUCKETS[0] if not in_head else BUCKETS[1] if not in_top10 else BUCKETS[2]
        f, g = (arm_scores[a][-1]["ndcg_at_10"] for a in ("fast", "global_fused"))
        ceiling = pool_ceiling(in_head, len(gold[q]))
        if max(f, g) > ceiling + EPSILON:
            raise ValueError("ranking exceeds gold pool ceiling")
        diagnostics.append(
            Diagnostic(
                q,
                canonical_category(categories[q]),
                bucket,
                f,
                g,
                g - f,
                ceiling,
                in_top10,
                len(set(global_rank[:10]) & gold[q]),
                first_positive(fast, gold[q]),
                first_positive(global_rank, gold[q]),
                fast[:10] != global_rank[:10],
            )
        )
    n = len(diagnostics)
    if not n:
        raise ValueError("empty diagnostic job")
    means = {
        arm: {metric: math.fsum(r[metric] for r in rows) / n for metric in rows[0]}
        for arm, rows in arm_scores.items()
    }
    gains = sorted(
        (r for r in diagnostics if r.delta > EPSILON), key=lambda r: (-r.delta, r.query_id)
    )
    losses = sorted(
        (r for r in diagnostics if r.delta < -EPSILON), key=lambda r: (r.delta, r.query_id)
    )
    misses = sorted((r for r in diagnostics if r.bucket == BUCKETS[0]), key=lambda r: r.query_id)
    return {
        "replayed_arm_means": means,
        "overall": aggregate(diagnostics, n),
        "opportunity_slices": {
            bucket: aggregate([r for r in diagnostics if r.bucket == bucket], n)
            for bucket in BUCKETS
        },
        "category_slices": {
            name: aggregate([r for r in diagnostics if r.category == name], n)
            for name in sorted(Counter(r.category for r in diagnostics))
        },
        "examples": {
            "largest_gains": [asdict(r) for r in gains[:2]],
            "largest_regressions": [asdict(r) for r in losses[:2]],
            "first_pool_miss": [asdict(r) for r in misses[:1]],
        },
    }


def require_close(actual: float, recorded: float) -> None:
    if not math.isclose(actual, recorded, rel_tol=0, abs_tol=EPSILON):
        raise ValueError("saved FC aggregate replay mismatch")


def verify_replay(analysis: dict, result: dict) -> None:
    if analysis["overall"]["queries"] != result["query_count"]:
        raise ValueError("query count differs from FC")
    for arm, values in analysis["replayed_arm_means"].items():
        for metric, actual in values.items():
            require_close(actual, result["means"][arm][metric])
    contrast = result["contrasts"]["F3_global_fused_vs_fast"]
    require_close(analysis["overall"]["delta"], contrast["delta"])
    if (
        analysis["overall"]["gains_regressions_unchanged"]
        != contrast["gains_regressions_unchanged"]
    ):
        raise ValueError("FC outcome counts differ")
    for category, values in analysis["category_slices"].items():
        prior = result["category_slices_descriptive"]["F3_global_fused_vs_fast"][category]
        if values["queries"] != prior["queries"]:
            raise ValueError("FC category count differs")
        for key, old in (("fast", "control"), ("global_fused", "candidate"), ("delta", "delta")):
            require_close(values[key], prior[old])


def main(argv: Sequence[str] | None = None) -> int:
    # job_inputs only loads/audits existing records and splits; rank_all is never called.
    from temporalproof.evaluation.final_cuda import job_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, default=Path("artifacts/cuda_20261201/final_cuda_v1")
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("experiments/results/final_cuda_v1")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output exists")
    manifest_path = args.results_dir / "verified_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    jobs = {}
    for name in JOBS:
        raw = args.runs_root / name
        expected_sha = manifest["summary_sha256"][name]
        if any(
            sha256_file(p) != expected_sha
            for p in (raw / "summary.json", args.results_dir / f"{name}.json")
        ):
            raise ValueError("original FC summary hash changed")
        summary = json.loads((raw / "summary.json").read_text())
        predictions_path = raw / "predictions.jsonl"
        if sha256_file(predictions_path) != summary["predictions_sha256"]:
            raise ValueError("FC predictions hash changed")
        records, ids, groups = job_inputs(
            name.replace("transfer_", "transfer:"), DEFAULT_ARCHIVE, DEFAULT_SPLIT
        )
        if len(set(groups.values())) != summary["result"]["group_count"]:
            raise ValueError("FC group count mismatch")
        by_id = {r.index: r for r in records}
        predictions = [json.loads(line) for line in predictions_path.read_text().splitlines()]
        analysis = analyze(
            predictions,
            {q: set(by_id[q].gold_docs_final_global) for q in ids},
            {q: by_id[q].category for q in ids},
        )
        verify_replay(analysis, summary["result"])
        jobs[name] = {
            "summary_sha256": expected_sha,
            "predictions_sha256": summary["predictions_sha256"],
            **analysis,
        }
        print(f"{name}: {len(ids)} saved predictions replayed", flush=True)
    output = {
        "stage": "FC-E1",
        "post_hoc": True,
        "new_model_inference": False,
        "protocol_sha256": sha256_file(PROTOCOL),
        "fc_manifest_sha256": sha256_file(manifest_path),
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "jobs": jobs,
        "scope": (
            "published binary qrels; gold diagnostics, not router features/training targets; "
            "no new confirmatory claims"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
