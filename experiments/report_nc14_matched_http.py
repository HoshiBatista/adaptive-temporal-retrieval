"""Rebuild measured matched-budget tables and descriptive block-spread figure."""

import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path("experiments/results/nc14_matched_http_v1.json")
    data = json.loads(path.read_text())
    checked = json.loads(
        Path("experiments/results/nc14_matched_http_verification_v1.json").read_text()
    )
    if sha256_file(path) != checked["result_sha256"]:
        raise ValueError("HTTP result differs from verified export")
    plan = json.loads(Path("configs/experiments/nc14_matched_http_v1.json").read_text())
    rows = data["workloads"]
    lines = [
        "# NC14 — настоящий HTTP-контроль при одинаковом числе CE-вызовов",
        "",
        "900измеренных requests и27warmups;100прежних validation queries/99groups.",
        "Один RTX5060Ti, FP32/eager/TF32off, frozen N1 weights/Company-only policy.",
        "Concurrency1, warm loopback, один сервер; порядок трёх методов чередуется.",
        f"Startup {data['startup_seconds']:.2f}s отдельно при существующем corpus-vector cache.",
        "",
        "| Block | Method | nDCG10 | Actual CE pairs | p50 ms | p95 ms | Requests/s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for b, block in enumerate(plan["blocks"]):
        for method in block["method_order"]:
            row = rows[f"block{b}_{method}"]
            lines.append(
                f"|{b}|{method}|{row['ndcg_at_10']:.6f}|{row['ce_pairs']}|"
                f"{row['p50_ms']:.2f}|{row['p95_ms']:.2f}|{row['requests_per_second']:.3f}|"
            )
    fig, ax = plt.subplots(figsize=(7, 4))
    summary = {}
    for i, method in enumerate(("adaptive", "shuffled", "global_fused")):
        values = [rows[f"block{b}_{method}"] for b in range(3)]
        xs = np.array([v["p50_ms"] for v in values])
        ys = np.array([v["ndcg_at_10"] for v in values])
        x, y = float(xs.mean()), float(ys.mean())
        ax.errorbar(
            x,
            y,
            xerr=[[x - xs.min()], [xs.max() - x]],
            yerr=[[y - ys.min()], [ys.max() - y]],
            fmt="o",
            capsize=4,
            color=f"C{i}",
        )
        ax.annotate(method, (x, y), xytext=(6, 8), textcoords="offset points")
        summary[method] = {
            "p50_range_ms": [float(xs.min()), float(xs.max())],
            "p95_range_ms": [min(v["p95_ms"] for v in values), max(v["p95_ms"] for v in values)],
            "mean_workload_seconds": float(np.mean([v["wall_seconds"] for v in values])),
        }
    ax.set_xlabel("HTTP p50 (ms), concurrency1")
    ax.set_ylabel("nDCG@10,100reused validation queries")
    ax.set_title("NC14: descriptive spread across three balanced blocks")
    ax.grid(alpha=0.2)
    ax.margins(x=0.2, y=0.25)
    fig.tight_layout()
    base = Path("docs/thesis/figures/nc14_matched_http")
    for suffix in (".png", ".svg"):
        fig.savefig(
            base.with_suffix(suffix),
            dpi=180,
            metadata={
                "Description": f"source SHA256 {sha256_file(path)}; descriptive block ranges"
            },
        )
        if suffix == ".svg":
            svg = base.with_suffix(suffix)
            svg.write_text("\n".join(s.rstrip() for s in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    primary = data["analysis"]["adaptive_minus_global_quality"]
    lines += [
        "",
        "Adaptive и shuffled выполнили ровно5800CE-пар в каждом блоке против10000у global.",
        f"Среднее время100requests: adaptive {summary['adaptive']['mean_workload_seconds']:.3f}s,",
        f"shuffled {summary['shuffled']['mean_workload_seconds']:.3f}s,",
        f"global {summary['global_fused']['mean_workload_seconds']:.3f}s.",
        "Это реальное исполнение с42%меньшим числом CE-пар, а не только offline cost proxy.",
        "",
        f"Adaptive-minus-global quality Δ{primary['delta']:+.6f},95%group CI{primary['interval']}.",
        f"Gains/regressions/ties: {primary['gains_regressions_ties']}.",
        "Неухудшение не установлено: NI margin не выбран, обычный интервал не доказывает",
        "эквивалентности. Это reused development, не свежая confirmatory оценка.",
        "",
        "![Measured cost and quality](thesis/figures/nc14_matched_http.png)",
        "",
        "Горизонтальные/вертикальные отрезки — min/max трёх блоков, не CI. Для shuffled",
        "меняется assignment CE к запросам; повторные100queries не дают300quality samples.",
        "Наблюдаемые средние shuffled ниже adaptive, но новый superiority test по трём",
        "перестановкам не заявляется. Исходный NC13 adaptive-minus-random-expectation",
        "интервал включает0; его вывод не заменён новым удобным сравнением.",
        "",
        "## Проверка и границы",
        "",
        "CPU replay проверил900traces, оригинальные published gold/validation IDs,",
        "все квантили и CE counts, повторяемость adaptive/global ranks, групповой контраст.",
        "Relevant source/helpers/plan совпадают с recorded clean commit67718fb; readiness",
        "profiles подтверждают CUDA, FP32, TF32off и обе frozen model identities.",
        "Shuffled — preassigned finite-workload контроль в клиенте, выбирающий настоящий",
        "fast/global путь до HTTP-вызова; не новый обученный/внедрённый онлайн-роутер.",
        "Его клиентское время учитывается; для его warmups вызывается global CE путь.",
        "Запросы выполнялись без другой GPU-задачи. Параллельно правилась документация",
        "и выполнялись небольшие CPU-проверки; startup отдельно, request peak VRAM",
        "не измерен. Production SLO, cold/WAN/browser и равные миллисекунды не заявляются.",
        "",
        "[Protocol](nc14_quality_latency_protocol.md),",
        "[result](../experiments/results/nc14_matched_http_v1.json),",
        "[CPU/source verification](../experiments/results/nc14_matched_http_verification_v1.json).",
        "Rebuild: `uv run --frozen python experiments/report_nc14_matched_http.py`.",
    ]
    Path("docs/nc14_matched_http_report_ru.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
