"""Static thesis figure from measured complete-request aggregate results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    source = Path("experiments/results/cuda_followup_20261201/request_latency.json")
    methods = json.loads(source.read_text())["summary"]["methods"]
    names = {
        "fast": "FT hybrid",
        "full_ce": "Full CE",
        "var_ce": "Fixed VAR",
        "family_router": "Learned router",
        "density_rule": "Density rule",
    }
    colors = dict(zip(names, ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"], strict=True))
    plt.rcParams.update({"svg.hashsalt": "temporalproof-cuda-followup", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, selected, title in [
        (axes[0], list(names), "All measured methods"),
        (axes[1], [n for n in names if n != "full_ce"], "Detail near fast-path quality"),
    ]:
        for name in selected:
            x = methods[name]["latency"]["mean_ms"]
            y = methods[name]["quality"]["ndcg_at_10"]
            ax.scatter(x, y, color=colors[name], s=45, zorder=3, label=names[name])
            offset = {
                "fast": (7, -14),
                "full_ce": (-49, 8),
                "var_ce": (7, -12),
                "family_router": (7, -12),
                "density_rule": (7, 9),
            }[name]
            if ax is not axes[0]:
                ax.annotate(
                    names[name], (x, y), xytext=offset, textcoords="offset points", fontsize=8
                )
        if ax is axes[0]:
            ax.legend(loc="lower left", fontsize=8)
        ax.set(xlabel="Mean complete warm request latency (ms)", ylabel="nDCG@10", title=title)
        ax.grid(alpha=0.2)
        ax.margins(x=0.2, y=0.2)
    fig.suptitle("Company validation495 · RTX5060Ti · concurrency1")
    fig.text(
        0.5,
        0.015,
        "Reused validation; point estimates imply no significance; not an HTTP load test.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    target = Path("docs/figures/cuda_followup_quality_latency.svg")
    target.parent.mkdir(exist_ok=True)
    fig.savefig(
        target, metadata={"Date": None, "Description": "Measured aggregate data: " + str(source)}
    )
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n")
    fig.savefig("/tmp/cuda-followup-quality-latency.png", dpi=140)


if __name__ == "__main__":
    main()
