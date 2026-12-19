"""Standalone development quality/call-budget and paired-interval figure."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    plt.rcParams["svg.hashsalt"] = "nc18-router"
    data = json.loads(Path("experiments/results/nc18_router_v1.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    policies, means = data["policies"], data["mean_ndcg10"]
    for name, label in (
        ("gain_full", "Gain"),
        ("gain_no_temporal", "No explicit time"),
        ("risk_full", "Risk"),
    ):
        points = [policies[f"{name}@{b}"] for b in ("0.25", "0.5", "0.75")]
        left.plot(
            [p["ce_pair_proxy_per_query"] for p in points],
            [p["ndcg_at_10"] for p in points],
            marker="o",
            label=label,
        )
    left.plot(
        [0, 100], [means["fast"], means["global"]], "--", color=".5", label="Random expectation"
    )
    oracle = sorted(
        {(p["ce_pair_proxy_per_query"], p["same_count_oracle_ndcg"]) for p in policies.values()}
        | {(0, means["fast"]), (100, means["global"])}
    )
    left.plot(
        *zip(*oracle, strict=True), linestyle=":", color="black", label="Outcome oracle (offline)"
    )
    deployed = policies["frozen_deployed"]
    left.scatter(
        deployed["ce_pair_proxy_per_query"],
        deployed["ndcg_at_10"],
        marker="X",
        s=80,
        color="#a74040",
        label="Frozen deployed",
    )
    left.set(
        xlabel="Mean CE pairs (proxy; no new latency)",
        ylabel="nDCG@10",
        title="408 development queries / 399 groups",
    )
    left.legend(fontsize=8, loc="upper left")
    names = list(data["primary_family"])
    for i, name in enumerate(names):
        c = data["primary_family"][name]
        mean = c["delta"]
        lo, hi = c["interval_98_3333"]
        right.errorbar(
            mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", capsize=5, color="#176779"
        )
    right.axvline(0, color=".5", linestyle="--")
    right.set(
        yticks=range(3),
        yticklabels=["Gain50 − random", "Gain50 − density", "Deployed − random"],
        xlabel="Paired nDCG@10 difference",
        title="98.3333% group intervals",
    )
    right.invert_yaxis()
    target = Path("docs/thesis/figures/nc18_router")
    fig.savefig(target.with_suffix(".png"), dpi=170)
    fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    path = target.with_suffix(".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
