"""Build the thesis figures from committed aggregates (plus one local per-query count).

Every plotted number is also written to docs/thesis/figures/figure_data.json. Palette: the
validated categorical slots 1-3 (blue, orange, aqua) plus neutral gray for controls; light
mode only (print). Aqua is below 3:1 contrast, so its marks always carry visible labels.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("docs/thesis/figures")
RES = Path("experiments/results")
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#ffffff"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e5e1",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def r2b_outcomes() -> dict:
    """Counts from the local Mac R2b per-query file (ignored artifact; counts are recorded)."""
    path = Path("artifacts/r2b/full_v3/validation_per_query.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    top10 = sum(r["e5_ft_hybrid"]["recall_at_10"] > 0 for r in rows)
    pool = sum(r["e5_ft_hybrid"]["recall_at_100"] > 0 for r in rows) - top10
    return {"top10": top10, "pool_only": pool, "none": len(rows) - top10 - pool}


def fig_outcomes(data: dict) -> None:
    r1 = load(RES / "r1_error_decomposition_v1.json")["results"]["validation"]["outcomes"]
    bm25 = {
        "top10": r1["positive_in_top10"],
        "pool_only": r1["positive_in_pool_below_top10"],
        "none": r1["no_positive_in_pool"],
    }
    ft = r2b_outcomes()
    data["fig1_candidate_outcomes_validation"] = {"bm25_whitespace": bm25, "r2b_ft_hybrid": ft}
    labels = ["BM25 (пробелы)", "Дообученный гибрид (R2b)"]
    parts = [
        ("top10", "в top-10", BLUE),
        ("pool_only", "в top-100, ниже 10", AQUA),
        ("none", "нет в top-100", ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for row, counts in enumerate([bm25, ft]):
        total, left = sum(counts.values()), 0.0
        for key, _, color in parts:
            width = 100 * counts[key] / total
            ax.barh(row, width, left=left, color=color, height=0.55, edgecolor=SURFACE, linewidth=2)
            if width > 6:
                ax.text(
                    left + width / 2,
                    row,
                    f"{width:.0f} %",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
            left += width
    ax.set_yticks([0, 1], labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Доля валидационных запросов, % (495)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    ax.legend(
        handles, [n for _, n, _ in parts], loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3
    )
    ax.set_title(
        "Где находится правильный фрагмент: отбор кандидатов до и после дообучения", loc="left"
    )
    fig.savefig(OUT / "fig1_candidate_outcomes.png")
    plt.close(fig)


def fig_categories(data: dict) -> None:
    s = load(RES / "category_slices_mac_v1/validation_r2b_ft_vs_zero_shot.json")["slices"]
    order = [
        ("multiple_versions", "Несколько версий"),
        ("content_changes", "Изменения"),
        ("historical", "Исторические"),
        ("implicit_time", "Неявное время"),
        ("exemptions", "Исключения"),
        ("emergency_temporary", "Экстренные"),
    ]
    data["fig2_categories"] = {k: s[k] for k, _ in order}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = range(len(order))
    for i, (key, _) in enumerate(order):
        a, b = s[key]["control"], s[key]["candidate"]
        ax.plot([a, b], [i, i], color=GRAY, linewidth=2, zorder=1)
        ax.scatter([a], [i], s=60, color=GRAY, zorder=2, edgecolor=SURFACE, linewidth=1.5)
        ax.scatter([b], [i], s=60, color=BLUE, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        ax.text(
            b + 0.008,
            i,
            f"+{s[key]['relative_delta'] * 100:.0f} %",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set_yticks(list(y), [n for _, n in order])
    ax.invert_yaxis()
    ax.set_xlabel("nDCG@10 на валидации")
    ax.set_xlim(0.1, 0.45)
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=GRAY, label="Гибрид без дообучения")
    ax.scatter([], [], color=BLUE, label="Дообученный гибрид (R2b)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_title("Прирост от дообучения по типам вопросов", loc="left")
    fig.savefig(OUT / "fig2_question_types.png")
    plt.close(fig)


def fig_pareto(data: dict) -> None:
    lat = load(RES / "cuda_followup_20261201/request_latency.json")
    methods = lat.get("summary", lat)["methods"]
    keys = {
        "Быстрый путь": "fast",
        "Полный CE": "full_ce",
        "VAR-CE": "var_ce",
        "Роутер по семьям": "family_router",
        "Правило плотности": "density_rule",
    }
    rows = {
        name: (methods[k]["latency"]["p50_ms"], methods[k]["quality"]["ndcg_at_10"])
        for name, k in keys.items()
    }
    data["fig3_quality_latency"] = {
        k: {"p50_ms": v[0], "ndcg_at_10": v[1]} for k, v in rows.items()
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    label_at = {
        "Быстрый путь": (70, 0.300),
        "Роутер по семьям": (118, 0.282),
        "Правило плотности": (125, 0.357),
        "VAR-CE": (200, 0.322),
        "Полный CE": (235, 0.245),
    }
    for name, (x, y) in rows.items():
        color = ORANGE if name == "Полный CE" else BLUE
        ax.scatter([x], [y], s=70, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.annotate(
            f"{name}: {y:.3f}, {x:.0f} мс",
            (x, y),
            xytext=label_at[name],
            fontsize=8.5,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 0.8},
        )
    ax.set_xlabel("Медианная задержка полного запроса, мс (RTX 5060 Ti, concurrency 1)")
    ax.set_ylabel("nDCG@10 (валидация)")
    ax.set_xlim(60, 340)
    ax.set_ylim(0.19, 0.368)
    ax.set_title("Качество и задержка полного запроса", loc="left", pad=12)
    fig.savefig(OUT / "fig3_quality_latency.png")
    plt.close(fig)


def fig_transfer(data: dict) -> None:
    res = load(RES / "cuda_followup_20261201/transfer.json")["summary"]["results"]
    names = [("university", "University"), ("terms_of_service", "Terms of Service"), ("law", "Law")]
    arms = [
        ("e5_zero_shot_hybrid", "Без дообучения", GRAY),
        ("e5_ft_hybrid", "Дообученный", BLUE),
        ("var_ce", "VAR-CE", AQUA),
    ]
    data["fig4_transfer"] = {
        d: {a: res[d]["means"][a]["ndcg_at_10"] for a, _, _ in arms} for d, _ in names
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.26
    for j, (arm, label, color) in enumerate(arms):
        xs = [i + (j - 1) * width for i in range(len(names))]
        values = [res[d]["means"][arm]["ndcg_at_10"] for d, _ in names]
        ax.bar(xs, values, width=width - 0.03, color=color, label=label)
        for x, v in zip(xs, values, strict=True):
            ax.text(x, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(names)), [n for _, n in names])
    ax.set_ylabel("nDCG@10 (все 3 000 запросов домена)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3)
    ax.set_ylim(0, 0.31)
    ax.set_title("Перенос без дообучения на три неиспользованных домена", loc="left")
    fig.savefig(OUT / "fig4_transfer.png")
    plt.close(fig)


def interval_plot(ax, rows, xlabel):
    for i, (_label, delta, low, high, color) in enumerate(rows):
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.scatter([delta], [i], s=55, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.text(high, i, f"  {delta:+.4f}", fontsize=8.5, color=INK, va="center")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    low_all, high_all = min(r[2] for r in rows), max(r[3] for r in rows)
    span = high_all - low_all
    ax.set_xlim(min(low_all, 0) - 0.05 * span, max(high_all, 0) + 0.22 * span)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def fig_ablations(data: dict) -> None:
    comparison = load(RES / "cuda_20261201/ablation_comparison.json")
    ablations = comparison.get("summary", comparison)["ablations"]
    names = {
        "a1_no_siblings": "A1: без соседних версий",
        "a2_no_lexical": "A2: без лексических негативов",
        "a3_in_batch_only": "A3: только внутри батча",
        "a4_no_alias_protection": "A4: без защиты от копий",
    }
    rows = []
    for key, label in names.items():
        c = ablations[key]["contrasts"]["e5_ft_dense.ndcg_at_10"]
        rows.append((label, c["delta"], *c["interval_0.9875"]))
    data["fig5_ablations_dense_vs_A0_bonferroni"] = {r[0]: r[1:] for r in rows}
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    interval_plot(
        ax,
        [(r[0], *r[1:], ORANGE if r[3] < 0 else GRAY) for r in rows],
        "Δ nDCG@10 плотного поиска к контролю A0 (интервал 98,75 %)",
    )
    ax.set_title("Что даёт эффект дообучения: абляции негативов (CUDA, 1 эпоха)", loc="left")
    fig.savefig(OUT / "fig5_ablations.png")
    plt.close(fig)


def fig_forest(data: dict) -> None:
    meta = load(RES / "var_meta_v1.json")
    names = {"university": "University", "terms_of_service": "Terms of Service", "law": "Law"}
    domains = meta["transfer_domains"]
    rows = [(names[d], domains[d]["delta"], *domains[d]["interval_95"], BLUE) for d in names]
    pooled = meta["transfer_pooled"]["fixed_effect"]
    rows.append(("Объединённо", pooled["delta"], *pooled["interval_95"], ORANGE))
    data["fig6_var_forest"] = {r[0]: r[1:4] for r in rows}
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    interval_plot(ax, rows, "Δ nDCG@10: VAR-CE минус быстрый путь (95 % ДИ)")
    ax.set_title("VAR-CE: малый, но систематический выигрыш по доменам переноса", loc="left")
    fig.savefig(OUT / "fig6_var_forest.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    for build in (
        fig_outcomes,
        fig_categories,
        fig_pareto,
        fig_transfer,
        fig_ablations,
        fig_forest,
    ):
        build(data)
    (OUT / "figure_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
