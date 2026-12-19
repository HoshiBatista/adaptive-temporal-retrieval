"""Standalone summary of the three fixed short-budget encoder development studies."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402


def main():
    plt.rcParams["svg.hashsalt"] = "nc20-22"
    data = {
        n: json.loads(
            Path(f"experiments/results/nc{n}_encoder_v{2 if n == 21 else 1}.json").read_text()
        )
        for n in (20, 21, 22)
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    names = ["reference", "optimizer1730", "optimizer1731", "mining1730", "mining1731"]
    for i, name in enumerate(names):
        value = data[20]["models"][name]["metrics"]["hybrid"]["ndcg10"]
        axes[0].plot(value, i, "o", color="#176779" if i < 3 else "#b16b29")
    axes[0].set(
        yticks=range(5),
        yticklabels=["Reference", "Optimizer 1730", "Optimizer 1731", "Mining 1730", "Mining 1731"],
        xlabel="Hybrid nDCG@10",
        title="Fixed support / 128 updates",
    )
    axes[0].invert_yaxis()
    for ax, stage, labels, keys in (
        (
            axes[1],
            21,
            ["Hybrid", "Dense"],
            ["other_minus_source_hybrid", "other_minus_source_dense"],
        ),
        (
            axes[2],
            22,
            ["Company", "KO dev"],
            ["anchor_minus_reference_company", "anchor_minus_reference_ko"],
        ),
    ):
        for i, key in enumerate(keys):
            row = data[stage]["primary_family"][key]
            delta = row["delta"]
            lo, hi = row["interval"]
            ax.errorbar(
                delta, i, xerr=[[delta - lo], [hi - delta]], fmt="o", capsize=5, color="#176779"
            )
        ax.axvline(0, color=".5", linestyle="--")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set(yticks=range(2), yticklabels=labels, xlabel="Paired nDCG@10 difference")
        ax.invert_yaxis()
    axes[1].set_title("Matched other − source\n97.5% group intervals")
    axes[2].set_title("Base anchor − reference\n97.5% group intervals")
    target = Path("docs/thesis/figures/nc20_22_encoder")
    fig.savefig(target.with_suffix(".png"), dpi=170)
    fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    path = target.with_suffix(".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
