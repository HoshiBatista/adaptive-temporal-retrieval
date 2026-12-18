"""Rebuild measured NC13 runtime tables and standalone thesis plots from exports."""

import json
from pathlib import Path

from temporalproof.data.source import sha256_file


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path("experiments/results/nc13_api_v1.json")
    data = json.loads(path.read_text())
    verified = json.loads(Path("experiments/results/nc13_api_verification_v1.json").read_text())
    if sha256_file(path) != verified["result_sha256"]:
        raise ValueError("API export differs from CPU-verified result")
    profile = json.loads(Path("experiments/results/nc13_gpu_profile_v1.json").read_text())
    policies = data["analysis"]["policies"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, metric in zip(axes, ("p50_ms", "p95_ms"), strict=True):
        for i, (method, value) in enumerate(policies.items()):
            latency = data["methods"][f"{method}_c1"][metric]
            ax.scatter(latency, value["ndcg_at_10"], color=f"C{i}", s=32)
            ax.annotate(
                method,
                (latency, value["ndcg_at_10"]),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_xlabel(f"Loopback HTTP {metric.replace('_ms', '')} (ms), concurrency 1")
        ax.grid(alpha=0.2)
        ax.margins(x=0.22, y=0.18)
    axes[0].set_ylabel("nDCG@10 (100 reused validation queries)")
    fig.suptitle("NC13: frozen N1 deployment, observed quality and latency")
    fig.tight_layout()
    base = Path("docs/thesis/figures/nc13_live_quality_latency")
    for suffix in (".png", ".svg"):
        fig.savefig(
            base.with_suffix(suffix),
            dpi=180,
            metadata={
                "Description": f"source SHA256 {sha256_file(path)}; descriptive observed means"
            },
        )
    plt.close(fig)
    lines = [
        "# NC13: реальные GPU/HTTP измерения",
        "",
        "Frozen N1-inner0 deployment, исходная Company-only409query Ridge policy без refit.",
        "100ранее наблюдавшихся validation queries /99groups; шесть методов × concurrency1/2.",
        "Всего1200HTTP requests:100запросов ×6методов ×2уровня concurrency; c1only для качества.",
        f"Startup {data['startup_seconds']:.2f}s отдельно, corpus-vector cache уже создан smoke.",
        "",
        "| Метод | nDCG10 | Mean CE pairs | p50 c1 ms | p95 c1 ms | p50 c2 ms | p95 c2 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, value in policies.items():
        first, second = (data["methods"][f"{method}_c{c}"] for c in (1, 2))
        lines.append(
            f"|{method}|{value['ndcg_at_10']:.6f}|{first['mean_ce_pairs']:.2f}|"
            f"{first['p50_ms']:.2f}|{first['p95_ms']:.2f}|"
            f"{second['p50_ms']:.2f}|{second['p95_ms']:.2f}|"
        )
    primary = data["analysis"]["primary_adaptive_minus_same_fraction_random"]
    lines += [
        "",
        f"Primary adaptive-minus-same-rate-random: delta {primary['delta']:.6f},",
        f"95%paired group CI {primary['interval']},2000draws/1729. Интервал включает0;",
        "преимущество не установлено. Это не доказательство эквивалентности.",
        "Adaptive использует58пар в среднем против100у global, но near-equality качества",
        "и non-inferiority отдельно не проверялись. Live random имеет долю.26, adaptive.58;",
        "same-rate random comparator вычислен offline и не доказывает равные миллисекунды.",
        "",
        "![Observed quality/latency](thesis/figures/nc13_live_quality_latency.png)",
        "",
        "## Проверка и границы",
        "",
        "CPU replay проверил1200трасс, hashes, nDCG/Recall по исходным опубликованным gold IDs,",
        "принадлежность validation и полное повторение группового анализа. Relevant core,",
        "helpers/configs совпадают с recorded commit090246c. Working-tree dirty flag был true",
        "и сохранён: параллельно готовился независимый data audit; чистый checkout не заявляется.",
        "Во время замера выполнялась небольшая CPU/network metadata-аудитная работа, без",
        "другой GPU-задачи. Фиксированный порядок методов, warm loopback, закрытая нагрузка",
        "и один inference lock ограничивают вывод: это development measurement, не production SLO.",
        "Request peak VRAM не измерен: profiles_at_ready отражают startup, а не весь workload.",
        "Статические N1 числа не объединяются с историческим full R2b/R3 leaderboard.",
        "",
        "## Короткий GPU-профиль",
        "",
        "Выбраны64самых длинных текста блока HSM73728:77824, без relevance labels.",
        "Каждый batch в отдельном CUDA процессе, FP32/eager/TF32off, eval/inference mode.",
        "| Batch | Peak allocated GiB | Forward for128docs s | Cache bitwise equal |",
        "|---|---:|---:|---|",
    ]
    for size, result in profile["batches"].items():
        m = result["measurement"]
        lines.append(
            f"|{size}|{m['profile']['peak_allocated_bytes'] / 1024**3:.3f}|"
            f"{sum(p['forward_seconds'] for p in m['phases']):.3f}|{m['reference_bitwise_equal']}|"
        )
    lines += [
        "",
        "В этой короткой пробе замедление не воспроизведено. Последующий полный4096document",
        "[allocator pilot](nc13_allocator_report_ru.md) воспроизвёл проблему и проверил",
        "resource-only cache release с bitwise parity. Короткие64документа были недостаточны",
        "для вывода об устойчивой работе; уникальная причина драйвера не установлена.",
        "",
        "[Protocol](nc13_protocol.md), [API export](../experiments/results/nc13_api_v1.json),",
        "[CPU verification](../experiments/results/nc13_api_verification_v1.json),",
        "[GPU pilot](../experiments/results/nc13_gpu_profile_v1.json).",
        "Rebuild: `uv run --frozen python experiments/report_nc13_runtime.py`.",
    ]
    Path("docs/nc13_gpu_and_api_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
