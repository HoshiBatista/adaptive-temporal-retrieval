"""Headline thesis results read from committed aggregates; missing files yield `None`."""

import json
from pathlib import Path

from temporalproof.service.schemas import ResearchMetric, ResearchSummary

TRANSFER = "cuda_followup_20261201/transfer.json"
LATENCY = "cuda_followup_20261201/request_latency.json"
METRICS = (
    # key, label, file, path to value, path to interval, unit
    (
        "r2b_delta",
        "Дообучение E5: прирост nDCG@10 (валидация)",
        "r2b_e5_finetune_v1.json",
        ("results", "validation", "primary", "ndcg_at_10", "delta"),
        ("results", "validation", "primary", "ndcg_at_10", "paired_group_95_interval"),
        "",
    ),
    (
        "r2b_ndcg",
        "nDCG@10 дообученного гибрида",
        "r2b_e5_finetune_v1.json",
        ("results", "validation", "primary", "ndcg_at_10", "e5_ft_hybrid"),
        None,
        "",
    ),
    (
        "full_ce_delta",
        "Полное переранжирование CE против быстрого пути",
        "r3_cross_encoder_v1.json",
        ("validation", "primary", "ndcg_at_10", "delta"),
        ("validation", "primary", "ndcg_at_10", "paired_group_95_interval"),
        "",
    ),
    (
        "var_pooled",
        "VAR-CE: объединённый эффект по трём доменам",
        "var_meta_v1.json",
        ("transfer_pooled", "fixed_effect", "delta"),
        ("transfer_pooled", "fixed_effect", "interval_95"),
        "",
    ),
    (
        "no_siblings",
        "Абляция: без соседних редакций",
        "cuda_20261201/ablation_comparison.json",
        ("summary", "ablations", "a1_no_siblings", "contrasts", "e5_ft_dense.ndcg_at_10", "delta"),
        (
            "summary",
            "ablations",
            "a1_no_siblings",
            "contrasts",
            "e5_ft_dense.ndcg_at_10",
            "interval_0.9875",
        ),
        "",
    ),
    (
        "rust_speedup",
        "Rust BM25: среднее время запроса",
        "e1_rust_bm25_v1.json",
        ("per_query_ms", "rust_score_and_top300", "mean"),
        None,
        "мс",
    ),
)
TRANSFER_ARMS = {
    "e5_zero_shot_hybrid": "zero_shot",
    "e5_ft_hybrid": "fine_tuned",
    "var_ce": "var_ce",
}


def _get(data, path):
    for key in path:
        data = data[key]
    return data


def load_summary(results: Path) -> ResearchSummary:
    cache: dict[str, dict | None] = {}

    def read(name: str) -> dict | None:
        if name not in cache:
            path = results / name
            cache[name] = json.loads(path.read_text()) if path.is_file() else None
        return cache[name]

    metrics = []
    for key, label, name, value_path, interval_path, unit in METRICS:
        data = read(name)
        value = interval = None
        if data is not None:
            try:
                value = float(_get(data, value_path))
                interval = [float(x) for x in _get(data, interval_path)] if interval_path else None
            except (KeyError, TypeError, IndexError):
                value = interval = None
        metrics.append(
            ResearchMetric(
                key=key, label=label, value=value, interval=interval, unit=unit, source=name
            )
        )
    latency, transfer = {}, {}
    if (data := read(LATENCY)) is not None:
        for method, row in data["summary"]["methods"].items():
            latency[method] = {k: float(v) for k, v in row["latency"].items() if k != "queries"}
    if (data := read(TRANSFER)) is not None:
        for domain, row in data["summary"]["results"].items():
            transfer[domain] = {
                out: float(row["means"][arm]["ndcg_at_10"])
                for arm, out in TRANSFER_ARMS.items()
                if arm in row["means"]
            }
    return ResearchSummary(metrics=metrics, latency_ms=latency, transfer=transfer)
