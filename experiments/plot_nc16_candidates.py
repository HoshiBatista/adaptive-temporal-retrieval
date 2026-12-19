"""Standalone paired-effect figure from the committed NC16 aggregate."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    plt.rcParams["svg.hashsalt"] = "temporalproof-nc16"
    data = json.loads(Path("experiments/results/nc16_candidates_v1.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, name, title in zip(
        axes,
        ("candidate_recall100", "fused_ndcg10"),
        ("Candidate Recall@100", "After fusion: nDCG@10"),
        strict=True,
    ):
        c = data["primary_family"][name]
        mean, (lo, hi) = c["delta"], c["interval_975"]
        ax.axvline(0, color="0.5", linewidth=1, linestyle="--")
        ax.errorbar(mean, 0, xerr=[[mean - lo], [hi - mean]], fmt="o", color="#176779", capsize=6)
        ax.set(
            title=title, xlabel="Balanced minus RRF (absolute difference)", yticks=[], ylim=(-1, 1)
        )
        ax.text(
            0.5,
            0.2,
            f"Delta {mean:+.6f}\n97.5% CI [{lo:+.6f}, {hi:+.6f}]",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
        )
    fig.suptitle(
        "NC16: equal-size candidate pools · 409 train queries / 399 groups\n"
        "Paired group bootstrap; neither primary contrast establishes improvement",
        fontsize=11,
    )
    target = Path("docs/thesis/figures/nc16_candidate_effects")
    fig.savefig(target.with_suffix(".png"), dpi=170)
    svg = target.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
