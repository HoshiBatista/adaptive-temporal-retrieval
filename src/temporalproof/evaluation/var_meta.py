"""VAR-M: pooled evidence for VAR-CE from committed aggregates only (no new inference).

Three transfer domains are independent samples evaluated with one frozen model, so their
deltas are pooled by inverse variance (fixed effect and DerSimonian-Laird random effects).
Standard errors are approximated from each domain's 95% group-bootstrap percentile interval
(half-width / 1.96). The three procedure seeds share the Company validation queries, so they
are dependent and are summarized descriptively, never pooled as independent evidence.
"""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

from temporalproof.data.source import sha256_file

RESULTS = Path("experiments/results/cuda_followup_20261201")
DOMAINS = ("university", "terms_of_service", "law")
SEEDS = (1729, 1730, 1731)
Z95 = 1.959963984540054


def se_from_interval(interval: Sequence[float]) -> float:
    low, high = interval
    if not high > low:
        raise ValueError("interval must have positive width")
    return (high - low) / (2 * Z95)


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def pool(deltas: Sequence[float], ses: Sequence[float]) -> dict:
    """Inverse-variance fixed effect and DerSimonian-Laird random effects."""
    if len(deltas) != len(ses) or len(deltas) < 2 or any(s <= 0 for s in ses):
        raise ValueError("need at least two estimates with positive standard errors")
    w = [1 / s**2 for s in ses]
    fixed = sum(wi * d for wi, d in zip(w, deltas, strict=True)) / sum(w)
    fixed_se = math.sqrt(1 / sum(w))
    q = sum(wi * (d - fixed) ** 2 for wi, d in zip(w, deltas, strict=True))
    df = len(deltas) - 1
    c = sum(w) - sum(wi**2 for wi in w) / sum(w)
    tau2 = max(0.0, (q - df) / c)
    w_re = [1 / (s**2 + tau2) for s in ses]
    random = sum(wi * d for wi, d in zip(w_re, deltas, strict=True)) / sum(w_re)
    random_se = math.sqrt(1 / sum(w_re))

    def summary(est: float, se: float) -> dict:
        return {
            "delta": est,
            "se": se,
            "interval_95": [est - Z95 * se, est + Z95 * se],
            "two_sided_p": normal_two_sided_p(est / se),
        }

    return {
        "fixed_effect": summary(fixed, fixed_se),
        "random_effects": summary(random, random_se),
        "cochran_q": q,
        "i_squared": max(0.0, (q - df) / q) if q > 0 else 0.0,
        "tau_squared": tau2,
    }


def binomial_two_sided_p(successes: int, trials: int) -> float:
    """Exact two-sided sign-test p-value for p = 0.5."""
    probs = [math.comb(trials, k) / 2**trials for k in range(trials + 1)]
    observed = probs[successes]
    return min(1.0, sum(p for p in probs if p <= observed * (1 + 1e-12)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    args = parser.parse_args(argv)
    transfer_path = RESULTS / "transfer.json"
    transfer = json.loads(transfer_path.read_text())["summary"]["results"]
    domains = {}
    for name in DOMAINS:
        family = transfer[name]["families"]["P4_var_ce"]
        domains[name] = {
            "delta": family["delta"],
            "interval_95": family["interval_95"],
            "se": se_from_interval(family["interval_95"]),
            "gains_regressions_unchanged": family["gains_regressions_unchanged"],
            "groups": transfer[name]["group_count"],
        }
    pooled = pool([d["delta"] for d in domains.values()], [d["se"] for d in domains.values()])
    gains = sum(d["gains_regressions_unchanged"][0] for d in domains.values())
    losses = sum(d["gains_regressions_unchanged"][1] for d in domains.values())

    seeds, seed_files = {}, {}
    for seed in SEEDS:
        path = RESULTS / f"seed{seed}_var_ce.json"
        result = json.loads(path.read_text())["summary"]["result"]["var_ce_a0.25"]["ndcg_at_10"]
        seeds[str(seed)] = {k: result[k] for k in ("fast", "var_ce", "delta", "interval_95")}
        seed_files[str(seed)] = sha256_file(path)
    seed_deltas = [s["delta"] for s in seeds.values()]

    output = {
        "stage": "VAR-M",
        "inputs_sha256": {"transfer": sha256_file(transfer_path), **seed_files},
        "transfer_domains": domains,
        "transfer_pooled": pooled,
        "transfer_changed_query_sign_test": {
            "gains": gains,
            "regressions": losses,
            "two_sided_p": binomial_two_sided_p(gains, gains + losses),
            "caveat": "queries within a domain are grouped, so this p is descriptive only",
        },
        "seeds_descriptive": {
            "per_seed": seeds,
            "mean_delta": sum(seed_deltas) / len(seed_deltas),
            "min_delta": min(seed_deltas),
            "max_delta": max(seed_deltas),
            "positive_point_estimates": sum(d > 0 for d in seed_deltas),
            "caveat": "seeds share the 495 validation queries; not pooled as independent",
        },
        "method_notes": [
            "SE approximated from 95% percentile group-bootstrap interval half-width / 1.96",
            "pooled intervals are normal approximations",
            "post hoc summary of already-reported pre-registered contrasts; no new inference",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps({"pooled": pooled, "sign": output["transfer_changed_query_sign_test"]}, indent=1)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
