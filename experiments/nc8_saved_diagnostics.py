"""Retrospective train-only target stability and prospective power sensitivity; no inference."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from temporalproof.data.source import sha256_file


def sign_table(first, second):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("aligned finite nonempty gains required")

    def signs(x):
        return np.where(abs(x) <= 1e-12, 0, np.sign(x)).astype(int)

    sa, sb = signs(a), signs(b)
    table = [[int(((sa == i) & (sb == j)).sum()) for j in (-1, 0, 1)] for i in (-1, 0, 1)]
    both = (sa != 0) & (sb != 0)
    return {
        "queries": len(a),
        "sign_order": [-1, 0, 1],
        "sign_confusion": table,
        "same_sign_fraction": float((sa == sb).mean()),
        "both_nonzero": int(both.sum()),
        "opposite_nonzero": int(((sa * sb) == -1).sum()),
        "mean_gain_small_fit": float(a.mean()),
        "mean_gain_large_fit": float(b.mean()),
        "mean_absolute_target_change": float(abs(a - b).mean()),
        "pearson": float(np.corrcoef(a, b)[0, 1]) if min(a.std(), b.std()) > 0 else None,
    }


def planning(values, groups, effects=(0.005, 0.01, 0.02), family_size=2):
    values = np.asarray(values, dtype=float)
    if (
        values.ndim != 1
        or len(values) != len(groups)
        or len(set(groups)) < 2
        or not np.isfinite(values).all()
        or family_size < 1
        or not effects
        or any(e <= 0 or not math.isfinite(e) for e in effects)
    ):
        raise ValueError("finite clustered development deltas required")
    unique = sorted(set(groups))
    n = len(values)
    g = len(unique)
    residuals = np.array(
        [sum(values[i] - values.mean() for i, x in enumerate(groups) if x == key) for key in unique]
    )
    se = float(np.sqrt(g / (g - 1) * sum(residuals**2)) / n)
    z = NormalDist().inv_cdf(1 - 0.05 / (2 * family_size)) + NormalDist().inv_cdf(0.8)
    return {
        "source_queries": n,
        "source_groups": g,
        "cluster_robust_se": se,
        "family_size_scenario": family_size,
        "power_scenario": 0.8,
        "required_groups_by_effect": {str(e): math.ceil(g * (z * se / e) ** 2) for e in effects},
        "mde_by_group_count": {
            str(k): z * se * math.sqrt(g / k) for k in (35, 150, 300, 798, 1100)
        },
        "scope": (
            "normal approximation using old development variance; external group "
            "independence/variance unverified; not observed power or chosen NI margin"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    old = json.loads(Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text())
    nc7 = json.loads(Path("experiments/results/nc7_nested_replication_v1.json").read_text())
    inputs = {}

    def read(root, digest):
        summary = json.loads((root / "summary.json").read_text())
        if (
            sha256_file(root / "summary.json") != digest
            or sha256_file(root / "outcomes.jsonl") != summary["outcomes_sha256"]
        ):
            raise ValueError("saved outcomes changed")
        rows = [json.loads(line) for line in (root / "outcomes.jsonl").open()]
        assert [r["query_id"] for r in rows] == summary["fold"]["score_ids"]
        if set(summary["fold"]["fit_ids"]) & set(summary["fold"]["score_ids"]):
            raise ValueError("fit/score overlap")
        inputs[str(root)] = digest
        return {r["query_id"]: r for r in rows}, summary

    small = {}
    small_sizes = {}
    for i in range(4):
        rows, s = read(
            Path(f"artifacts/router_nested_cuda_v1/inner{i}"),
            old["upstream_summary_sha256"][f"inner{i}"],
        )
        small.update(rows)
        small_sizes.update({q: len(s["fold"]["fit_ids"]) for q in rows})
    power_rows = []
    groups = []
    large = {}
    large_sizes = {}
    rows, s = read(
        Path("artifacts/router_nested_cuda_v1/outer"), old["upstream_summary_sha256"]["outer"]
    )
    for q, r in rows.items():
        power_rows.append(r)
        groups.append(str(q))
    group_map = json.loads(Path("configs/splits/router_nested_train_v1.json").read_text())[
        "group_of"
    ]
    groups = [str(group_map[str(r["query_id"])]) for r in power_rows]
    for index, root in (
        (1, Path("artifacts/nc7_nested_replication_v1/outer1/outer")),
        (2, Path("artifacts/nc7_resume_20261210_v1/outer2/outer")),
    ):
        rows, s = read(root, nc7["folds"][str(index)]["outer_summary_sha256"])
        large.update(rows)
        large_sizes.update({q: len(s["fold"]["fit_ids"]) for q in rows})
        for q, r in rows.items():
            power_rows.append(r)
            groups.append(str(group_map[str(q)]))
    ids = sorted(set(small) & set(large))

    def gain(r):
        return r["quality"]["global_fused"]["ndcg_at_10"] - r["quality"]["fast"]["ndcg_at_10"]

    shift = sign_table([gain(small[q]) for q in ids], [gain(large[q]) for q in ids])
    shift.update(
        small_fit_query_counts=sorted({small_sizes[q] for q in ids}),
        large_fit_query_counts=sorted(set(large_sizes.values())),
        causal_train_size_effect_identified=False,
        confounders=["fit composition", "E5 candidate pools", "CE parameters", "sample size"],
    )
    if len({r["query_id"] for r in power_rows}) != len(power_rows):
        raise ValueError("power queries duplicated")
    result = {
        "stage": "NC8_SAVED_TRAIN_DIAGNOSTICS",
        "scope": "retrospective previously observed train outcomes only",
        "target_shift": shift,
        "external_power_sensitivity_global_minus_fast": planning(
            [gain(r) for r in power_rows], groups
        ),
        "input_summary_sha256": inputs,
        "new_model_inference": False,
        "new_dataset_queries_read": False,
        "final_hypotheses_or_NI_margin_frozen": False,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("input_summary_sha256",)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
