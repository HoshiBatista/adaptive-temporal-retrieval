"""FC-P: approximate power and minimum detectable effects for the FC test447 family.

Each contrast's per-group spread is recovered from a development 95% group-bootstrap
interval (SE = half-width / 1.96; SD_group ~= SE * sqrt(groups)), then rescaled to the
435 test groups. With the frozen Bonferroni level (1 - 0.05/3, two-sided) this gives the
minimum detectable effect at 80% power and the power for plausible effect sizes taken from
earlier development estimates. Written after the FC protocol freeze and before any FC
inference; it changes no decision rule. Normal approximation; descriptive planning only.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import NormalDist

from temporalproof.data.source import sha256_file

TEST_GROUPS = 435
ALPHA, FAMILY = 0.05, 3
RES = Path("experiments/results")


def sources() -> dict:
    r2b = json.loads((RES / "r2b_e5_finetune_v1.json").read_text())
    f1 = r2b["results"]["validation"]["primary"]["ndcg_at_10"]
    seed = json.loads((RES / "cuda_followup_20261201/seed1729_var_ce.json").read_text())
    f2 = seed["summary"]["result"]["var_ce_a0.25"]["ndcg_at_10"]
    n1 = json.loads((RES / "router_nested_cuda_v1/evaluation.json").read_text())
    n1 = n1.get("summary", n1)
    f3 = n1["always_deep_vs_fast"]["global_fused"]
    return {
        "F1_fast_vs_zero_shot_hybrid": {
            "source": "R2b validation primary (Mac)",
            "interval_95": f1["paired_group_95_interval"],
            "groups": 462,
            "plausible_effects": {"validation estimate": f1["delta"]},
        },
        "F2_var_ce_vs_fast": {
            "source": "CUDA seed-1729 VAR validation",
            "interval_95": f2["interval_95"],
            "groups": 462,
            "plausible_effects": {
                "pooled transfer (VAR-M)": 0.0022,
                "mean of three CUDA seeds": 0.0035,
                "Mac validation": 0.0055,
            },
        },
        "F3_global_fused_vs_fast": {
            "source": "N1 procedural outer holdout (train)",
            "interval_95": f3["interval_95"],
            "groups": n1["groups"],
            "plausible_effects": {"N1 outer": f3["delta"], "internal dev": 0.034215},
        },
    }


def planning(interval: Sequence[float], groups: int, test_groups: int = TEST_GROUPS) -> dict:
    z95 = NormalDist().inv_cdf(0.975)
    se_dev = (interval[1] - interval[0]) / (2 * z95)
    se_test = se_dev * (groups / test_groups) ** 0.5
    z_alpha = NormalDist().inv_cdf(1 - ALPHA / FAMILY / 2)
    mde = (z_alpha + NormalDist().inv_cdf(0.8)) * se_test
    return {"se_dev": se_dev, "se_test": se_test, "z_bonferroni": z_alpha, "mde_80": mde}


def power(effect: float, se_test: float, z_alpha: float) -> float:
    return NormalDist().cdf(effect / se_test - z_alpha)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    args = parser.parse_args(argv)
    out = {}
    for name, spec in sources().items():
        plan = planning(spec["interval_95"], spec["groups"])
        out[name] = {
            **spec,
            **plan,
            "power": {
                label: power(effect, plan["se_test"], plan["z_bonferroni"])
                for label, effect in spec["plausible_effects"].items()
            },
        }
    result = {
        "stage": "FC-P",
        "test_groups": TEST_GROUPS,
        "level": f"two-sided Bonferroni 1-{ALPHA}/{FAMILY}",
        "inputs_sha256": {
            p: sha256_file(RES / p)
            for p in (
                "r2b_e5_finetune_v1.json",
                "cuda_followup_20261201/seed1729_var_ce.json",
                "router_nested_cuda_v1/evaluation.json",
            )
        },
        "contrasts": out,
        "note": "planning approximation written after the FC freeze, before FC inference",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for name, c in out.items():
        print(
            f"{name}: SE_test {c['se_test']:.4f}, MDE80 {c['mde_80']:.4f}, "
            + ", ".join(f"{k} {v:.2f}" for k, v in c["power"].items())
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
