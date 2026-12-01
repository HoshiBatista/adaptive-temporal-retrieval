"""Aggregate-only exports; checkpoint weights, texts, ranks and per-query rows stay local."""

import argparse
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import TransferConfig
from temporalproof.routing.adaptive import mixed_quality
from temporalproof.routing.cross_validation import grouped_interval

ROOT = Path("artifacts/cuda_20261201")
PUBLIC = Path("experiments/results/cuda_followup_20261201")


def export(run, name):
    path = ROOT / run / "summary.json"
    data = {"summary_sha256": sha256_file(path), "summary": json.loads(path.read_text())}
    target = PUBLIC / (name + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data["summary"]


def router_report():
    company = export("family_router_v1", "family_router_company")
    transfer = export("t1_combined_v1", "transfer")
    rows = read_rows(ROOT / "var_ce_validation_v1/per_query.jsonl")
    scores = {
        r["query_id"]: r["router_score"]
        for r in read_rows(ROOT / "family_router_v1/validation_decisions.jsonl")
    }
    features = {
        r["query_id"]: r["features"]
        for r in read_rows(ROOT / "family_router_v1/validation_decisions.jsonl")
    }
    from temporalproof.evaluation.family_router import matched_top

    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    groups = {q: str(min(g)) for g in split.groups["validation"] for q in g}
    ids = sorted(scores)
    outcomes = {r["query_id"]: r for r in rows}
    fast = np.array([outcomes[q]["fast"]["ndcg_at_10"] for q in ids])
    deep = np.array([outcomes[q]["var_ce_a0.25"]["ndcg_at_10"] for q in ids])
    contrasts = {}
    for budget, threshold in company["thresholds"].items():
        learned = np.array([scores[q] > threshold for q in ids])
        density = matched_top(
            [features[q]["top10_mean_pairwise_jaccard"] for q in ids], ids, int(learned.sum())
        )
        delta = mixed_quality(fast, deep, learned) - mixed_quality(fast, deep, density)
        contrasts[budget] = {
            "delta": float(delta.mean()),
            "interval_95": grouped_interval(delta, [groups[q] for q in ids], 1729, 2000),
            "matched_calls": int(learned.sum()),
        }
    summary = {
        "stage": "FAMILY_ROUTER_ANALYSIS",
        "company_learned_minus_matched_density": contrasts,
        "transfer_primary": {
            d: {k: v for k, v in r["families"].items() if k.startswith(("P5", "P6"))}
            for d, r in transfer["results"].items()
        },
        "scope": "frozen Company-trained policies; cached analysis, no inference or tuning",
        "cost_scope": "matched call counts, not equal realized GPU time",
    }
    return summary


def robustness_report():
    entries = []
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    group = {q: str(min(g)) for g in split.groups["validation"] for q in g}
    for seed, run in [
        (1729, "var_ce_validation_v1"),
        (1730, "robustness/seed1730/var_ce"),
        (1731, "robustness/seed1731/var_ce"),
    ]:
        result = export(run, f"seed{seed}_var_ce")
        rows = read_rows(ROOT / run / "per_query.jsonl")
        values = {
            arm: np.array([r[arm]["ndcg_at_10"] for r in rows]) for arm in ("fast", "var_ce_a0.25")
        }
        labels = [group[r["query_id"]] for r in rows]
        entries.append(
            {
                "seed": seed,
                "fast": float(values["fast"].mean()),
                "var_ce": float(values["var_ce_a0.25"].mean()),
                "var_minus_fast": result["result"]["var_ce_a0.25"]["ndcg_at_10"],
                "conditional_group_ci": {
                    arm: grouped_interval(v, labels, 1729, 2000) for arm, v in values.items()
                },
            }
        )
        if seed != 1729:
            export(f"robustness/seed{seed}/r2b", f"seed{seed}_r2b")
            export(f"robustness/seed{seed}/r3", f"seed{seed}_r3")
    return {
        "stage": "PROCEDURE_SEED_ROBUSTNESS",
        "seeds": entries,
        "dispersion": {
            arm: {
                "mean": float(np.mean([r[arm] for r in entries])),
                "sample_sd": float(np.std([r[arm] for r in entries], ddof=1)),
                "min": min(r[arm] for r in entries),
                "max": max(r[arm] for r in entries),
            }
            for arm in ("fast", "var_ce")
        },
        "scope": "procedure seeds change internal-dev partition, mining and optimization; "
        "validation split stays fixed. No best-seed selection for transfer. Three seeds "
        "are descriptive; no population seed-confidence claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("router", "robustness", "latency"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output exists")
    if args.phase == "router":
        summary = router_report()
    elif args.phase == "robustness":
        summary = robustness_report()
    else:
        summary = export("request_latency_v1", "request_latency")
    args.output_dir.mkdir(parents=True)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    (args.output_dir / "summary.json").write_text(text)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / (args.phase + "_analysis.json")).write_text(text)
    if args.phase == "router":
        config = TransferConfig.model_validate_json(
            Path("configs/experiments/cuda_20261201/t1_combined.json").read_text()
        )
        assert config.var_alpha == 0.25  # report config stays pinned


if __name__ == "__main__":
    main()
