"""Train-only development precision planning; no selected NI margin or fresh-test claim."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from nc9_analysis import contrast

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import SplitManifest


def planning(delta, groups):
    values = np.asarray(delta, dtype=float)
    if len(values) != len(groups) or len(set(groups)) < 2 or not np.isfinite(values).all():
        raise ValueError("aligned finite deltas and at least two groups required")
    mean = float(values.mean())
    unique = sorted(set(groups))
    influence = np.array(
        [sum(v - mean for v, g in zip(values, groups, strict=True) if g == s) for s in unique]
    ) / len(values)
    se = float(np.sqrt(len(unique) / (len(unique) - 1) * np.dot(influence, influence)))
    effective_sd = se * math.sqrt(len(unique))
    z = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.8)
    return {
        "queries": len(values),
        "groups": len(unique),
        "pilot_mean_quality_minus_full": mean,
        "cluster_influence_standard_error": se,
        "effective_group_sd_for_planning": effective_sd,
        "ni_margin_sensitivity": {
            str(eps): {
                "approx_groups_at_zero_true_loss": max(2, math.ceil((z * effective_sd / eps) ** 2))
            }
            for eps in (0.0025, 0.005, 0.01, 0.02)
        },
        "selected_ni_margin": None,
        "confirmatory_ni_executed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo = args.evidence_repo
    plan_path = repo / "configs/experiments/nc9_matched_steps_v1.json"
    plan = json.loads(plan_path.read_text())
    split_path = repo / "data/splits/company_policies_v1.json"
    split = SplitManifest.model_validate_json(split_path.read_text())
    if sha256_file(split_path) != plan["split_sha256"] or not set(plan["score_ids"]) <= set(
        split.query_ids("train")
    ):
        raise ValueError("pilot is not exclusively official training data")
    root = repo / "artifacts/nc9_matched_steps_v1"
    reference = repo / "artifacts/router_nested_cuda_v1/inner0"
    paths = [
        plan_path,
        split_path,
        root / "router_decisions.json",
        reference / "summary.json",
        reference / "outcomes.jsonl",
        root / "n1241_seed1729/step388/summary.json",
        root / "n1241_seed1729/step388/outcomes.jsonl",
    ]
    summary = json.loads(paths[-2].read_text())
    if sha256_file(paths[-1]) != summary["outcomes_sha256"]:
        raise ValueError("checkpoint outcomes drift")
    ref = json.loads((reference / "summary.json").read_text())
    if (
        sha256_file(reference / "summary.json") != plan["reference_summary_sha256"]
        or sha256_file(reference / "outcomes.jsonl") != ref["outcomes_sha256"]
    ):
        raise ValueError("reference outcomes drift")
    policy = json.loads((root / "router_decisions.json").read_text())
    ids = plan["router_score_ids"]
    if policy["score_ids"] != ids:
        raise ValueError("route query ordering drift")
    fast = {
        r["query_id"]: r["quality"]["fast"]["ndcg_at_10"]
        for r in map(json.loads, (reference / "outcomes.jsonl").read_text().splitlines())
    }
    deep = {
        r["query_id"]: r["ndcg_at_10"] for r in map(json.loads, paths[-1].read_text().splitlines())
    }
    full = np.array([deep[q] for q in ids])
    baseline = np.array([fast[q] for q in ids])
    routed = np.where(policy["policies"]["mean_full"]["deep"], full, baseline)
    groups = [str(plan["group_of"][str(q)]) for q in ids]
    result = {
        "scope": "train-only observed NC9 development; planning approximation, not confirmatory NI",
        "fixed_policy": "NC9 mean_full; seed1729 full-data step388 CE",
        "official_train_only_verified": True,
        "pilot": planning(routed - full, groups),
        "pilot_paired_group_interval": contrast(routed, full, groups, 1),
        "input_sha256": {str(p.relative_to(repo)): sha256_file(p) for p in paths},
        "runner_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(Path("docs/nc14_quality_latency_protocol.md")),
        "new_model_or_policy_fit": False,
        "warning": "Normal approximation assumes transferable variance and zero true loss; unverified.",
    }
    with Path("experiments/results/nc14_precision_pilot_v1.json").open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["pilot"]))


if __name__ == "__main__":
    main()
