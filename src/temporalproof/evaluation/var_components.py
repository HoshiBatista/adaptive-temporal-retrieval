"""Train-only, retrospective VAR error slices and fixed-logit component ablations."""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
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
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.error_decomposition import char_trigrams, explicit_dates
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.training.contrastive import internal_dev_groups


class ComponentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    seed: int
    device: str
    partition: str
    expected_queries: int = Field(ge=1)
    internal_dev_modulus: int = Field(ge=2)
    family_depth: int = Field(ge=2)
    touch_top: int = Field(ge=1)
    min_family_size: int = Field(ge=2)
    tau: float = Field(gt=0, le=1)
    alpha: float = Field(ge=0, le=1)
    shuffle_replicates: int = Field(ge=2)
    bootstrap_samples: int = Field(ge=100)
    pair_max_length: int
    batch_size: int
    r3_weights: str
    r3_weights_sha256: str
    paths: dict[str, str]
    sha256: dict[str, str]
    primary_contrasts: dict[str, tuple[str, str]]
    provenance: str
    no_fit: bool
    validation_transfer_test_scored: bool


def component_rankings(
    ranking: Sequence[int],
    labels: Sequence[int],
    ce: Mapping[int, float],
    *,
    alpha: float,
    touch_top: int,
    min_size: int,
) -> dict[str, list[int]]:
    """All component controls use the exact same logits and stable fast-position ties."""
    if (
        len(ranking) != len(labels)
        or len(set(ranking)) != len(ranking)
        or set(ce) != set(ranking)
        or not np.isfinite(list(ce.values())).all()
    ):
        raise ValueError("complete finite logits for unique head candidates required")
    selected = families_to_score(labels, touch_top, min_size)
    member_scores = {
        d: float(ce[d]) for d, lab in zip(ranking, labels, strict=True) if lab in selected
    }
    global_scores = fused_scores(ranking, [0] * len(ranking), dict(ce), alpha)
    position = {d: i for i, d in enumerate(ranking)}
    return {
        "fast": list(ranking),
        "global_ce": sorted(ranking, key=lambda d: (-ce[d], position[d])),
        "global_fused": sorted(ranking, key=lambda d: (-global_scores[d], position[d])),
        **{
            name: family_rerank(
                ranking, labels, selected, fused_scores(ranking, labels, member_scores, a)
            )
            for name, a in [("family_ce", 1.0), ("family_fused", alpha), ("family_fast_only", 0.0)]
        },
    }


def shuffled_logits(ranking, labels, ce, *, seed, query_id, replicate):
    """Permute values within families only; no qrels or realized gains enter the seed."""
    output = {}
    for lab in sorted(set(labels)):
        members = [d for d, label in zip(ranking, labels, strict=True) if label == lab]
        key = f"{seed}:var-shuffle:{query_id}:{lab}:{replicate}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
        values = rng.permutation([ce[d] for d in members])
        output.update(zip(members, values.tolist(), strict=True))
    return output


def paired_summary(delta, groups, config, level=0.95):
    a = np.asarray(delta, dtype=float)
    return {
        "queries": len(a),
        "groups": len(set(groups)),
        "delta": float(a.mean()),
        "interval_95": grouped_interval_at(a, groups, config.seed, config.bootstrap_samples, 0.95),
        "adjusted_level": level,
        "interval_adjusted": grouped_interval_at(
            a, groups, config.seed, config.bootstrap_samples, level
        ),
        "gains_regressions_unchanged": [
            int((a > 1e-12).sum()),
            int((a < -1e-12).sum()),
            int((abs(a) <= 1e-12).sum()),
        ],
    }


def load_inputs(config):
    if (
        config.partition != "internal_dev_train"
        or not config.no_fit
        or config.validation_transfer_test_scored
    ):
        raise ValueError("only retrospective training internal-dev is authorized")
    for name, path in config.paths.items():
        if sha256_file(Path(path)) != config.sha256[name]:
            raise ValueError("input changed: " + name)
    if sha256_file(Path(config.r3_weights) / "model.safetensors") != config.r3_weights_sha256:
        raise ValueError("checkpoint changed")
    records = load_archive_records(DEFAULT_ARCHIVE)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    verify_split(split, records, ARCHIVE_SHA256)
    dev = internal_dev_groups(split.groups["train"], config.seed, config.internal_dev_modulus)
    ids = sorted(q for q in split.query_ids("train") if q in dev)
    if len(ids) != config.expected_queries:
        raise ValueError("development subset changed")
    candidates = {r["query_id"]: r["ranking"] for r in read_rows(Path(config.paths["candidates"]))}
    reference = {
        r["query_id"]: r["rankings"]
        for r in read_rows(Path(config.paths["reference_predictions"]))
        if r["model"] == "r3"
    }
    features = {
        r["query_id"]: r["features"]
        for r in read_rows(Path(config.paths["features"]))
        if r["partition"] == "internal_dev"
    }
    if set(reference) != set(ids) or set(features) != set(ids):
        raise ValueError("reference/feature partitions differ from training dev")
    by_id = {r.index: r for r in records}
    texts = {d.global_doc_id: d.text for r in records for d in r.docs_ko}
    source = {d.global_doc_id: r.index for r in records for d in r.docs_ko}
    groups = {q: f"train:{min(g)}" for g in split.groups["train"] for q in g}
    structures = {}
    for q in ids:
        head = candidates[q][: config.family_depth]
        labels = families_from_pairs(
            len(head), pair_similarities([char_trigrams(texts[d]) for d in head]), config.tau
        )
        selected = families_to_score(labels, config.touch_top, config.min_family_size)
        structures[q] = (head, labels, selected)
    return ids, by_id, texts, source, groups, candidates, reference, features, structures


def error_analysis(config, inputs, output):
    ids, by_id, texts, source, groups, candidates, reference, features, structures = inputs
    rows = []
    for q in ids:
        head, labels, selected = structures[q]
        gold = set(by_id[q].gold_docs_final_global)
        fast = ndcg_at_k(candidates[q], gold, 10)
        var = ndcg_at_k(reference[q]["0.25"], gold, 10)
        members = [
            [d for d, label in zip(head, labels, strict=True) if label == lab] for lab in selected
        ]
        mixed = sum(bool(set(m) & gold) and bool(set(m) - gold) for m in members)
        rows.append(
            {
                "query_id": q,
                "group": groups[q],
                "category": by_id[q].category,
                "fast_ndcg_at_10": fast,
                "var_ndcg_at_10": var,
                "delta": var - fast,
                "family_ce_ndcg_at_10": ndcg_at_k(reference[q]["1.0"], gold, 10),
                "selected_family_count": len(selected),
                "max_selected_family_size": max(map(len, members), default=0),
                "rank_changed": reference[q]["0.25"] != candidates[q],
                "family_ce_rank_changed": reference[q]["1.0"] != candidates[q],
                "pairs": sum(map(len, members)),
                "query_date_count": features[q]["query_explicit_date_count"],
                "hybrid_relative_margin": features[q]["hybrid_relative_margin"],
                "judged_positive_in_head": bool(set(head) & gold),
                "mixed_judgment_families": int(mixed),
                "source_mixed_families": sum(len({source[d] for d in m}) > 1 for m in members),
            }
        )
    write_rows(output / "per_query.jsonl", rows)
    slices = {
        "date_present": lambda r: r["query_date_count"] > 0,
        "date_absent": lambda r: r["query_date_count"] == 0,
        "max_family_size_le2": lambda r: r["max_selected_family_size"] <= 2,
        "max_family_size_gt2": lambda r: r["max_selected_family_size"] > 2,
        "pairs_le10": lambda r: r["pairs"] <= 10,
        "pairs_11_20": lambda r: 10 < r["pairs"] <= 20,
        "pairs_gt20": lambda r: r["pairs"] > 20,
        "hybrid_margin_le0.1": lambda r: r["hybrid_relative_margin"] <= 0.1,
        "hybrid_margin_gt0.1": lambda r: r["hybrid_relative_margin"] > 0.1,
        "no_judged_positive_head": lambda r: not r["judged_positive_in_head"],
        "judged_positive_head": lambda r: r["judged_positive_in_head"],
        "mixed_judgments_selected": lambda r: r["mixed_judgment_families"] > 0,
        "uniform_judgments_selected": lambda r: r["mixed_judgment_families"] == 0,
        "mixed_source_records": lambda r: r["source_mixed_families"] > 0,
        "single_source_families": lambda r: r["source_mixed_families"] == 0,
    }
    summary_slices = {}
    for name, predicate in slices.items():
        sub = [r for r in rows if predicate(r)]
        summary_slices[name] = (
            None
            if not sub
            else {
                **paired_summary([r["delta"] for r in sub], [r["group"] for r in sub], config),
                "fast_mean": float(np.mean([r["fast_ndcg_at_10"] for r in sub])),
                "var_mean": float(np.mean([r["var_ndcg_at_10"] for r in sub])),
            }
        )
    gains = sorted(
        [r for r in rows if r["delta"] > 1e-12], key=lambda r: (-r["delta"], r["query_id"])
    )[:5]
    losses = sorted(
        [r for r in rows if r["delta"] < -1e-12], key=lambda r: (r["delta"], r["query_id"])
    )[:5]
    cases = []
    for row in gains + losses:
        q = row["query_id"]
        before = candidates[q][:10]
        after = reference[q]["0.25"][:10]
        gold = set(by_id[q].gold_docs_final_global)
        cases.append(
            {
                "query_id": q,
                "query": by_id[q].query_ko,
                "query_dates": sorted(str(d) for d in explicit_dates(by_id[q].query_ko)),
                "delta": row["delta"],
                "documents": [
                    {
                        "doc_id": d,
                        "text": texts[d],
                        "fast_position": before.index(d) + 1 if d in before else None,
                        "var_position": after.index(d) + 1 if d in after else None,
                        "judged_relevant": d in gold,
                        "explicit_dates": sorted(str(x) for x in explicit_dates(texts[d])),
                    }
                    for d in dict.fromkeys(before + after)
                ],
            }
        )
    write_rows(output / "cases_private.jsonl", cases)
    return {
        "stage": "VAR_TRAIN_ERROR_ANALYSIS",
        "overall": paired_summary([r["delta"] for r in rows], [r["group"] for r in rows], config),
        "slices": summary_slices,
        "rank_changed_queries": sum(r["rank_changed"] for r in rows),
        "family_ce_rank_changed_queries": sum(r["family_ce_rank_changed"] for r in rows),
        "top_gains": gains,
        "top_regressions": losses,
        "unchanged_despite_family_ce_metric_change": sum(
            abs(r["delta"]) <= 1e-12
            and abs(r["family_ce_ndcg_at_10"] - r["fast_ndcg_at_10"]) > 1e-12
            for r in rows
        ),
        "scope": "post-hoc training diagnostic; gold-derived slices forbidden as router features; "
        "unknown/nonjudged documents are not proven irrelevant; no new model fit",
    }


def ablation(config, inputs, output):
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    ids, by_id, texts, _, groups, candidates, reference, _, structures = inputs
    model = PortableCrossEncoder(Path(config.r3_weights), device=config.device, seed=config.seed)
    if model.weights_sha256 != config.r3_weights_sha256:
        raise ValueError("loaded checkpoint mismatch")
    predictions = []
    for index, q in enumerate(ids):
        head, labels, selected = structures[q]
        values, elapsed = model.score(
            by_id[q].query_ko,
            [texts[d] for d in head],
            max_length=config.pair_max_length,
            batch_size=config.batch_size,
        )
        ce = dict(zip(head, values.tolist(), strict=True))
        arms = component_rankings(
            head,
            labels,
            ce,
            alpha=config.alpha,
            touch_top=config.touch_top,
            min_size=config.min_family_size,
        )
        shuffled = []
        for rep in range(config.shuffle_replicates):
            permuted = shuffled_logits(
                head, labels, ce, seed=config.seed, query_id=q, replicate=rep
            )
            scored = {
                d: permuted[d] for d, label in zip(head, labels, strict=True) if label in selected
            }
            shuffled.append(
                family_rerank(
                    head, labels, selected, fused_scores(head, labels, scored, config.alpha)
                )
            )
        predictions.append(
            {
                "query_id": q,
                "rankings": {n: r + candidates[q][config.family_depth :] for n, r in arms.items()},
                "full_head_ce": ce,
                "shuffled_heads": shuffled,
                "full_head_seconds": elapsed,
            }
        )
        if (index + 1) % 50 == 0:
            print(f"VAR components CUDA {index + 1}/{len(ids)}", flush=True)
    model.release_cache()
    write_rows(output / "predictions.jsonl", predictions)
    # All predictions (including controls) persisted before the first metric.
    rows = []
    permutation_means = []
    for pred in predictions:
        q = pred["query_id"]
        gold = set(by_id[q].gold_docs_final_global)
        values = {name: ndcg_at_k(ranking, gold, 10) for name, ranking in pred["rankings"].items()}
        shuffled = np.array([ndcg_at_k(ranking, gold, 10) for ranking in pred["shuffled_heads"]])
        permutation_means.append(shuffled)
        rows.append(
            {
                "query_id": q,
                **values,
                "shuffled_family_fused": float(shuffled.mean()),
                "independent_family_fused": ndcg_at_k(reference[q]["0.25"], gold, 10),
            }
        )
    write_rows(output / "per_query.jsonl", rows)
    old_ce = {
        r["query_id"]: r["ce_ft"]["ndcg_at_10"]
        for r in read_rows(Path(config.paths["r3_summary"]).parent / "internal_dev_per_query.jsonl")
    }
    parity = {
        "family_fast_only_rank_mismatches": sum(
            p["rankings"]["family_fast_only"] != candidates[p["query_id"]] for p in predictions
        ),
        "cached_family_full_rank_mismatches": sum(
            p["rankings"]["family_fused"] != reference[p["query_id"]]["0.25"] for p in predictions
        ),
        "cached_family_metric_mismatches": sum(
            abs(r["family_fused"] - r["independent_family_fused"]) > 1e-12 for r in rows
        ),
        "cached_global_ce_metric_mismatches": sum(
            abs(r["global_ce"] - old_ce[r["query_id"]]) > 1e-12 for r in rows
        ),
    }
    if parity["family_fast_only_rank_mismatches"]:
        raise ValueError("fast-only ablation must preserve candidates exactly")
    level = 1 - 0.05 / len(config.primary_contrasts)
    contrast = {
        name: {
            "candidate": candidate,
            "control": control,
            **paired_summary(
                [r[candidate] - r[control] for r in rows],
                [groups[r["query_id"]] for r in rows],
                config,
                level,
            ),
        }
        for name, (candidate, control) in config.primary_contrasts.items()
    }
    null_means = np.mean(permutation_means, axis=0)
    return {
        "stage": "VAR_COMPONENT_ABLATION",
        "query_count": len(ids),
        "group_count": len({groups[q] for q in ids}),
        "means": {
            name: float(np.mean([r[name] for r in rows])) for name in rows[0] if name != "query_id"
        },
        "contrasts": contrast,
        "parity": parity,
        "shuffle_control": {
            "replicates": config.shuffle_replicates,
            "mean": float(null_means.mean()),
            "replicate_mean_sd": float(null_means.std(ddof=1)),
            "monte_carlo_se_of_control_mean": float(
                null_means.std(ddof=1) / np.sqrt(config.shuffle_replicates)
            ),
        },
        "scope": "reused train dev; shared full-head logits, no independent confirmation "
        "or selective-latency claim; all contrasts exploratory",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("errors", "ablation"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output exists")
    config = ComponentConfig.model_validate_json(args.config.read_text())
    inputs = load_inputs(config)
    args.output_dir.mkdir(parents=True)
    _write_json(
        args.output_dir / "plan.json",
        {
            "config": config.model_dump(),
            "config_sha256": sha256_file(args.config),
            "protocol_sha256": sha256_file(Path("docs/var_components_protocol.md")),
            "source": source_snapshot(Path.cwd()),
        },
    )
    summary = (error_analysis if args.phase == "errors" else ablation)(
        config, inputs, args.output_dir
    )
    summary.update(
        config=config.model_dump(),
        config_sha256=sha256_file(args.config),
        source_snapshot_sha256=source_snapshot(Path.cwd())["source_snapshot_sha256"],
        validation_transfer_test_scored=False,
        no_fit=True,
    )
    _write_json(args.output_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k in ("stage", "overall", "means", "contrasts", "parity")
            }
        )
    )


if __name__ == "__main__":
    main()
