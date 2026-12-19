"""Frozen matched-recipe development study; no reserved/validation/test evaluation."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc17_precision as pilot
from nc18_router_analysis import benefit_auc, fit_candidates, matched_top, policy_summary, predict

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.adaptive import FEATURE_NAMES

ROOT = Path("artifacts/nc18_router_v1")
TRAIN = ROOT / "training"
SCORE = Path("artifacts/nc17_precision_http_v2")
PLAN = Path("configs/experiments/nc18_router_v1.json")
EXPORT = Path("experiments/results/nc18_router_v1.json")
PROTOCOL = Path("docs/nc18_router_protocol.md")
RESERVE = Path("configs/experiments/nc17_reserved_cohort_v1.json")


def prepare():
    previous = pilot.read(Path("configs/experiments/nc17_precision_http_v2.json"))
    inner = pilot.read(Path("artifacts/router_nested_cuda_v1/inner0/fold.json"))
    ids, score_ids = sorted(inner["score_ids"]), previous["ids"]
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    groups = {q: str(min(g)) for g in split.groups["train"] for q in g}
    if len(ids) != 409 or not set(ids) <= set(split.query_ids("train")):
        raise ValueError("requires409official training queries")
    blocked = set(inner["fit_ids"]) | set(score_ids)
    if {groups[q] for q in ids} & {groups[q] for q in blocked}:
        raise ValueError("model-fit/router-score group leakage")
    hashes = dict(previous["hashes"])
    paths = [
        Path(__file__),
        Path("experiments/nc18_router_analysis.py"),
        PROTOCOL,
        RESERVE,
        Path("experiments/results/nc17_precision_http_v2.json"),
        SCORE / "traces.jsonl",
        SCORE / "terminal.json",
    ]
    hashes.update({str(p): sha256_file(p) for p in paths})
    pilot.write_new(
        PLAN,
        {
            "ids": ids,
            "group_of": {str(q): groups[q] for q in ids},
            "score_ids": score_ids,
            "score_group_of": previous["group_of"],
            "cache": previous["cache"],
            "hashes": hashes,
            "source_snapshot_sha256": previous["source_snapshot_sha256"],
            "scope": "historically exposed official-train development; no confirmatory inference",
            "primary_family_size": 3,
            "primary_budget": 0.5,
            "seed": 1729,
            "input_normalization": "HTTP query.strip",
            "selected_ni_margin": None,
            "reserve_outcomes_opened": False,
        },
    )


def configure_collector():
    original = pilot.projected_inputs

    def normalized(ids, *, labels=False):
        value = original(ids, labels=labels)
        if labels:
            return value
        docs, queries = value
        return docs, {q: text.strip() for q, text in queries.items()}

    pilot.projected_inputs = normalized
    pilot.ROOT, pilot.PLAN, pilot.PROTOCOL = TRAIN, PLAN, PROTOCOL
    return pilot


def quality(root, ids):
    traces = pilot.rows(root / "traces.jsonl")
    if [r["query_id"] for r in traces] != ids:
        raise ValueError("query order differs")
    gold = pilot.projected_inputs(set(ids), labels=True)
    return {
        m: np.array([ndcg_at_k(r["rankings"][m], gold[r["query_id"]], 10) for r in traces])
        for m in ("fast", "global_fused", "adaptive")
    }


def freeze():
    plan = pilot.read(PLAN)
    pilot.check(plan)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("clean committed source required for policy freeze")
    training = pilot.rows(TRAIN / "traces.jsonl")
    scoring = pilot.rows(SCORE / "traces.jsonl")
    if [r["query_id"] for r in training] != plan["ids"] or [r["query_id"] for r in scoring] != plan[
        "score_ids"
    ]:
        raise ValueError("feature trace coverage differs")
    terminal = pilot.read(TRAIN / "terminal.json")
    if terminal["state"] != "finished" or terminal["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("training trace not finalized")
    for name, digest in terminal["hashes"].items():
        if sha256_file(TRAIN / name) != digest:
            raise ValueError("training collection drift")
    values = quality(TRAIN, plan["ids"])
    features = [r["features"] for r in training]
    models = fit_candidates(
        features,
        values["global_fused"] - values["fast"],
        [plan["group_of"][str(q)] for q in plan["ids"]],
    )
    scores = predict(models, [r["features"] for r in scoring])
    # No score-set labels/quality are loaded above: decisions must exist before evaluation.
    masks = {"frozen_deployed": [r["route"]["deep"] for r in scoring]}
    for name, model in models.items():
        for budget, threshold in model["thresholds"].items():
            masks[f"{name}@{budget}"] = (scores[name] > threshold).tolist()
        masks[f"{name}@positive"] = (scores[name] > 0).tolist()
    primary_count = sum(masks["gain_full@0.5"])
    density = np.array([r["features"]["top10_mean_pairwise_jaccard"] for r in scoring])
    masks["density_matched_primary"] = matched_top(
        density, plan["score_ids"], primary_count
    ).tolist()
    pilot.write_new(
        ROOT / "frozen.json",
        {
            "models": models,
            "masks": masks,
            "scores": {k: v.tolist() for k, v in scores.items()},
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "plan_sha256": sha256_file(PLAN),
            "training_terminal_sha256": sha256_file(TRAIN / "terminal.json"),
            "score_gold_loaded_for_fit": False,
        },
    )


def evaluate():
    plan, frozen = pilot.read(PLAN), pilot.read(ROOT / "frozen.json")
    pilot.check(plan)
    if frozen["plan_sha256"] != sha256_file(PLAN) or frozen[
        "training_terminal_sha256"
    ] != sha256_file(TRAIN / "terminal.json"):
        raise ValueError("frozen policy input drift")
    values = quality(SCORE, plan["score_ids"])
    fast, deep = values["fast"], values["global_fused"]
    masks = {k: np.array(v, dtype=bool) for k, v in frozen["masks"].items()}
    traces = pilot.rows(SCORE / "traces.jsonl")
    replay_scores = predict(frozen["models"], [r["features"] for r in traces])
    for name, score in replay_scores.items():
        if not np.allclose(score, frozen["scores"][name], atol=1e-12, rtol=0):
            raise ValueError("portable prediction drift")
        for b, t in frozen["models"][name]["thresholds"].items():
            if not np.array_equal(score > t, masks[f"{name}@{b}"]):
                raise ValueError("pre-gold route drift")
        if not np.array_equal(score > 0, masks[f"{name}@positive"]):
            raise ValueError("positive threshold route drift")
    deployed = np.array([r["route"]["deep"] for r in traces])
    if not np.array_equal(deployed, masks["frozen_deployed"]) or not np.array_equal(
        np.where(deployed, deep, fast), values["adaptive"]
    ):
        raise ValueError("deployed route drift")
    ids, gain = plan["score_ids"], deep - fast
    policies = {name: policy_summary(fast, deep, mask, ids) for name, mask in masks.items()}
    mixed = {name: fast + mask * gain for name, mask in masks.items()}
    primary = "gain_full@0.5"
    comparisons = {
        "gain50_minus_same_count_random_expectation": mixed[primary]
        - (fast + masks[primary].mean() * gain),
        "gain50_minus_density_same_count": mixed[primary] - mixed["density_matched_primary"],
        "deployed_minus_same_count_random_expectation": mixed["frozen_deployed"]
        - (fast + deployed.mean() * gain),
    }
    groups = [plan["score_group_of"][str(q)] for q in ids]
    intervals = {
        name: {
            "delta": float(delta.mean()),
            "interval_98_3333": grouped_interval_at(delta, groups, 1729, 4000, 1 - 0.05 / 3),
        }
        for name, delta in comparisons.items()
    }
    bins = []
    order = np.lexsort((np.array(ids), replay_scores["gain_full"]))
    for index in np.array_split(order, 5):
        bins.append(
            {
                "queries": len(index),
                "mean_predicted_gain": float(replay_scores["gain_full"][index].mean()),
                "mean_observed_gain": float(gain[index].mean()),
            }
        )
    feature_audit = {
        name: {
            "missing_queries": sum(r["features"][name] is None for r in traces),
            "distinct_nonmissing_values": len(
                {r["features"][name] for r in traces if r["features"][name] is not None}
            ),
        }
        for name in FEATURE_NAMES
    }
    return {
        "scope": plan["scope"],
        "queries": len(ids),
        "groups": len(set(groups)),
        "plan_sha256": sha256_file(PLAN),
        "frozen_sha256": sha256_file(ROOT / "frozen.json"),
        "source_commit": frozen["source_commit"],
        "mean_ndcg10": {
            "fast": float(fast.mean()),
            "global": float(deep.mean()),
            "unconstrained_outcome_oracle": float(np.maximum(fast, deep).mean()),
        },
        "gain_counts": {
            "positive": int((gain > 1e-12).sum()),
            "negative": int((gain < -1e-12).sum()),
            "tie": int((abs(gain) <= 1e-12).sum()),
        },
        "policies": policies,
        "primary_family": intervals,
        "benefit_auc_descriptive": {
            **{k: benefit_auc(v, gain) for k, v in replay_scores.items()},
            "deployed": benefit_auc(np.array([r["route"]["score"] for r in traces]), gain),
        },
        "gain_full_equal_count_calibration_bins_descriptive": bins,
        "score_features": feature_audit,
        "training_queries": len(plan["ids"]),
        "actual_training_collection_ce_pairs": pilot.read(TRAIN / "terminal.json")[
            "actual_ce_pairs"
        ],
        "new_policy_http_latency_measured": False,
        "reserve_outcomes_opened": False,
        "selected_ni_margin": None,
        "confirmatory_ni_executed": False,
        "service_policy_changed": False,
        "warning": (
            "Historically exposed development; thresholds are not hard online caps. "
            "Oracle uses outcomes offline. No universal routing or NI claim."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "freeze", "evaluate", "verify"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "collect":
        ROOT.mkdir(exist_ok=False)
        configure_collector().run()
    elif action == "freeze":
        freeze()
    else:
        result = evaluate()
        if action == "verify":
            if result != pilot.read(EXPORT):
                raise ValueError("NC18 replay differs")
            print("NC18 route/quality/paired-group replay passed")
        else:
            pilot.write_new(EXPORT, result)
            print(json.dumps(result["primary_family"]))


if __name__ == "__main__":
    main()
