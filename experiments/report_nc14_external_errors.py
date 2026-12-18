"""Build descriptive external-error report/standalone figure from verified aggregates."""

import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path("experiments/results/nc14_external_errors_v1.json")
    result = json.loads(path.read_text())
    domains = result["domains"]
    names = list(domains)
    count = np.array([domains[d]["tuned_fusion"]["queries"] for d in names])
    pool = np.array([domains[d]["tuned_fusion"]["no_positive_pool"] for d in names])
    head = np.array([domains[d]["tuned_fusion"]["no_positive_head"] for d in names])
    if not ((0 <= pool) & (pool <= head) & (head <= count)).all():
        raise ValueError("impossible candidate coverage counts")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    left = np.zeros(len(names))
    for values, label, color in (
        (pool, "No judged positive in fast pool", "#c96a61"),
        (head - pool, "Judged positive only below rank100", "#d8ad5a"),
        (count - head, "Judged positive in head100", "#5c9b88"),
    ):
        ax.barh(names, values / count * 100, left=left, label=label, color=color)
        left += values / count * 100
    ax.set_xlabel("Queries (%) within each completed domain")
    ax.set_xlim(0, 100)
    ax.set_title("NC14: candidate coverage before CE (published judgments)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8, ncol=1)
    fig.tight_layout()
    image = Path("docs/thesis/figures/nc14_external_candidate_bottlenecks")
    for suffix in (".png", ".svg"):
        fig.savefig(
            image.with_suffix(suffix),
            dpi=180,
            bbox_inches="tight",
            metadata={"Description": f"source SHA256 {sha256_file(path)}"},
        )
        if suffix == ".svg":
            svg = image.with_suffix(suffix)
            svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    lines = [
        "# NC14 — где теряется качество внешнего переноса",
        "",
        f"External terminal `{result['external_terminal_state']}`; только CPU-verified domains.",
        "Описательный post-hoc разбор, без нового fit/выбора модели/значимости подгрупп.",
        "Ниже gains/regressions относятся к tuned fusion против tuned hybrid на том же пуле.",
        "",
        "| Domain | N | Pool misses | Head misses | Head ceiling | Fusion delta | Gain/loss/tie |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name in names:
        row = domains[name]["tuned_fusion"]
        lines.append(
            f"|{name}|{row['queries']}|{row['no_positive_pool']}|{row['no_positive_head']}|{row['mean_ideal_head_ndcg_at_10']:.6f}|{row['mean_delta']:+.6f}|{row['gains_regressions_ties']}|"
        )
    lines += [
        "",
        "![Candidate bottlenecks](thesis/figures/nc14_external_candidate_bottlenecks.png)",
        "",
        "Отсутствие published positive в head100 ограничивает любую перестановку этого",
        "head. Ideal-head ceiling — offline diagnostic с gold, не внедрённый алгоритм",
        "и не routing feature. Неполные qrels не позволяют назвать unjudged нерелевантным.",
        "",
        "| Domain | Top10 gained/lost | Recall100 delta max | Router delta | Gain/loss/tie |",
        "|---|---|---:|---:|---|",
    ]
    for name in names:
        fusion, router = domains[name]["tuned_fusion"], domains[name]["router"]
        lines.append(
            f"|{name}|{fusion['top10_positive_gained']}/{fusion['top10_positive_lost']}|{fusion['max_abs_recall100_delta']:.6f}|{router['mean_delta']:+.6f}|{router['gains_regressions_ties']}|"
        )
    lines += [
        "",
        "Router-fast delta не является primary P3: P3 сравнивает с random expectation",
        "той же доли CE. Его исходный скорректированный интервал сохраняется в NC13r.",
        "Доменное среднее не подменяет pooled family и не доказывает причинный языковой",
        "или временной механизм. Число CE в external — proxy, не новый live HTTP замер.",
        "",
        "## Симметричные примеры",
        "",
        "До5максимальных улучшений и до5ухудшений на домен, ties по query ID; только IDs/числа.",
        "",
        "| Domain | Direction | Query ID | Fast nDCG10 | Fused nDCG10 | Delta |",
        "|---|---|---|---:|---:|---:|",
    ]
    for name in names:
        for side in ("best_examples", "worst_examples"):
            for row in domains[name]["tuned_fusion"][side]:
                lines.append(
                    f"|{name}|{side}|{row['query_id']}|{row['fast_ndcg_at_10']:.6f}|{row['candidate_ndcg_at_10']:.6f}|{row['delta']:+.6f}|"
                )
    lines += [
        "",
        "Исходные docs/model/rank/gold hashes сверены до расчёта. Raw texts не публикуются.",
        f"Analysis export SHA256: `{sha256_file(path)}`.",
        "[Protocol](nc14_external_error_protocol.md),",
        "[export](../experiments/results/nc14_external_errors_v1.json).",
        "Rebuild: `uv run --frozen python experiments/report_nc14_external_errors.py`.",
    ]
    Path("docs/nc14_external_error_report_ru.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
