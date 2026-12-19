"""Standalone paired-language effect figure from the frozen NC17 primary family."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    plt.rcParams["svg.hashsalt"] = "nc17-transfer"
    result = json.loads(Path("experiments/results/nc17_transfer_v1.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    names = ["ko_tuning", "en_tuning", "paired_language_interaction"]
    for i, name in enumerate(names):
        c = result["primary_family"][name]
        lo, hi = c["interval_983333"]
        mean = c["delta"]
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", capsize=6, color="#176779")
    ax.axvline(0, color=".5", linestyle="--", linewidth=1)
    ax.set(
        yticks=range(3),
        yticklabels=[
            "Korean: tuned minus zero",
            "English: tuned minus zero",
            "Paired difference: KO minus EN",
        ],
        xlabel="Absolute hybrid nDCG@10 difference",
        title=(
            "NC17: 592 unit queries / 375 original-question groups\n"
            "98.3333% paired group intervals; all include zero"
        ),
    )
    ax.invert_yaxis()
    target = Path("docs/thesis/figures/nc17_paired_transfer")
    fig.savefig(target.with_suffix(".png"), dpi=170)
    svg = target.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
