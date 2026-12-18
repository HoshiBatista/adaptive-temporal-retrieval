"""NUM: check that headline numbers quoted in the thesis match the committed aggregates.

Each claim is a text template from a thesis chapter whose `{}` slots are filled from
`experiments/results/*.json`, formatted the way the thesis writes numbers (decimal comma,
typographic minus). The check fails if a rendered claim is missing from the chapter, so
either the text or the data drifted. Line breaks are normalised to single spaces first.
"""

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

THESIS = Path("docs/thesis")
RESULTS = Path("experiments/results")

R2B = "r2b_e5_finetune_v1.json"
R3 = "r3_cross_encoder_v1.json"
META = "var_meta_v1.json"
LAT = "cuda_followup_20261201/request_latency.json"
E1 = "e1_rust_bm25_v1.json"
ABL = "cuda_20261201/ablation_comparison.json"
TRANSFER = "cuda_followup_20261201/transfer.json"
POWER = "fc_power_v1.json"
CAT = "category_slices_mac_v1/validation_r2b_ft_vs_zero_shot.json"
R1 = "r1_error_decomposition_v1.json"
SVC = "service_benchmark_v1.json"

R2B_NDCG = ("results", "validation", "primary", "ndcg_at_10")
R3_VS_FAST = ("validation", "primary")
META_FE = ("transfer_pooled", "fixed_effect")
ABL_NDCG = ("summary", "ablations", "{}", "contrasts", "e5_ft_dense.ndcg_at_10", "delta")


@dataclass(frozen=True)
class Value:
    file: str
    path: tuple
    digits: int = 4
    signed: bool = False
    scale: float = 1.0


@dataclass(frozen=True)
class Claim:
    chapter: str
    template: str
    values: tuple[Value, ...]


def lat(method: str, stat: str = "p50_ms") -> Value:
    return Value(LAT, ("summary", "methods", method, "latency", stat), 0)


def abl(name: str, digits: int = 4) -> Value:
    path = tuple(name if part == "{}" else part for part in ABL_NDCG)
    return Value(ABL, path, digits, signed=True)


def svc(mode: str) -> tuple[Value, Value, Value]:
    return (
        Value(SVC, ("load", mode, "p50_ms"), 0),
        Value(SVC, ("load", mode, "p95_ms"), 0),
        Value(SVC, ("load", mode, "requests_per_second"), 1),
    )


def p1(domain: str) -> Value:
    return Value(
        TRANSFER,
        ("summary", "results", domain, "families", "P1_dense_finetuning", "delta"),
        signed=True,
    )


CLAIMS = (
    Claim(
        "07_results.md",
        "**Δ nDCG@10 = {} [{}; {}]**",
        (
            Value(R2B, (*R2B_NDCG, "delta"), signed=True),
            Value(R2B, (*R2B_NDCG, "paired_group_95_interval", 0), signed=True),
            Value(R2B, (*R2B_NDCG, "paired_group_95_interval", 1), signed=True),
        ),
    ),
    Claim(
        "00_abstract.md",
        "0,193 → 0,341, 95 % доверительный интервал разности [{}; {}]",
        (
            Value(R2B, (*R2B_NDCG, "paired_group_95_interval", 0), 3),
            Value(R2B, (*R2B_NDCG, "paired_group_95_interval", 1), 3),
        ),
    ),
    Claim(
        "08_conclusion.md",
        "({} → {})",
        (
            Value(R2B, (*R2B_NDCG, "e5_zero_shot_hybrid"), 3),
            Value(R2B, (*R2B_NDCG, "e5_ft_hybrid"), 3),
        ),
    ),
    Claim(
        "07_results.md",
        "Recall@100 вырос на {}",
        (Value(R2B, ("results", "validation", "primary", "recall_at_100", "delta"), signed=True),),
    ),
    Claim(
        "07_results.md",
        "0,3407 до {}, Δ = {} [{}; {}]",
        (
            Value(R3, (*R3_VS_FAST, "ndcg_at_10", "ce_ft")),
            Value(R3, (*R3_VS_FAST, "ndcg_at_10", "delta"), signed=True),
            Value(R3, (*R3_VS_FAST, "ndcg_at_10", "paired_group_95_interval", 0), signed=True),
            Value(R3, (*R3_VS_FAST, "ndcg_at_10", "paired_group_95_interval", 1), signed=True),
        ),
    ),
    Claim(
        "00_abstract.md",
        "трём доменам {} [{}; {}]",
        (
            Value(META, (*META_FE, "delta"), signed=True),
            Value(META, (*META_FE, "interval_95", 0), signed=True),
            Value(META, (*META_FE, "interval_95", 1), signed=True),
        ),
    ),
    Claim(
        "07_results.md",
        "Q = {}, I² ≈ {} %",
        (
            Value(META, ("transfer_pooled", "cochran_q"), 2),
            Value(META, ("transfer_pooled", "i_squared"), 0, scale=100),
        ),
    ),
    Claim(
        "07_results.md",
        "улучшились {}, ухудшились {}",
        (
            Value(META, ("transfer_changed_query_sign_test", "gains"), 0),
            Value(META, ("transfer_changed_query_sign_test", "regressions"), 0),
        ),
    ),
    Claim(
        "07_results.md",
        "Δ = {} / {} / {} для University / Terms of Service / Law",
        (p1("university"), p1("terms_of_service"), p1("law")),
    ),
    Claim(
        "08_conclusion.md",
        "быстрый путь {} / {} мс, VAR-CE {} / {} мс, роутер по семьям {} / {} мс, "
        "полное переранжирование {} / {} мс",
        (
            lat("fast"),
            lat("fast", "p95_ms"),
            lat("var_ce"),
            lat("var_ce", "p95_ms"),
            lat("family_router"),
            lat("family_router", "p95_ms"),
            lat("full_ce"),
            lat("full_ce", "p95_ms"),
        ),
    ),
    Claim(
        "05_method.md",
        "составляет {} мс для быстрого пути и {} мс с VAR-CE",
        (lat("fast"), lat("var_ce")),
    ),
    Claim(
        "07_results.md",
        "| Python (`rank_bm25`) | {} мс | {} мс | {} мс | {} мс |",
        tuple(
            Value(E1, ("per_query_ms", "python_score_and_top300", s), 2)
            for s in ("mean", "p50", "p95", "p99")
        ),
    ),
    Claim(
        "07_results.md",
        "| **Rust (PyO3)** | **{} мс** | {} мс | {} мс | {} мс |",
        tuple(
            Value(E1, ("per_query_ms", "rust_score_and_top300", s), 2)
            for s in ("mean", "p50", "p95", "p99")
        ),
    ),
    Claim(
        "07_results.md",
        "| A1 — без соседних версий | {} | {} |",
        (
            Value(ABL, ("summary", "ablations", "a1_no_siblings", *ABL_NDCG[3:-1], "candidate")),
            abl("a1_no_siblings"),
        ),
    ),
    Claim(
        "07_results.md", "| A3 — только внутри батча | 0,2821 | {} |", (abl("a3_in_batch_only"),)
    ),
    Claim("01_introduction.md", "без соседних негативов: {}", (abl("a1_no_siblings", 3),)),
    Claim(
        "07_results.md",
        "| F1 | {} | ≈ {} при +0,148 |",
        (
            Value(POWER, ("contrasts", "F1_fast_vs_zero_shot_hybrid", "mde_80"), 3),
            Value(
                POWER,
                ("contrasts", "F1_fast_vs_zero_shot_hybrid", "power", "validation estimate"),
                2,
            ),
        ),
    ),
    Claim(
        "07_results.md",
        "| F2 (VAR-CE) | {} | {} при +0,0022",
        (
            Value(POWER, ("contrasts", "F2_var_ce_vs_fast", "mde_80"), 3),
            Value(POWER, ("contrasts", "F2_var_ce_vs_fast", "power", "pooled transfer (VAR-M)"), 2),
        ),
    ),
    Claim(
        "07_results.md",
        "| Несколько версий | 77 | 0,143 → 0,325 | +0,182 [+0,123; +0,242] | {} % |",
        (Value(CAT, ("slices", "multiple_versions", "relative_delta"), 0, signed=True, scale=100),),
    ),
    Claim(
        "06_implementation.md",
        "совпали с файлом кандидатов R2b в {} случаях из 495",
        (Value(SVC, ("parity", "fast_top50_identical_to_r2b_candidates"), 0),),
    ),
    Claim("06_implementation.md", "| Быстрый путь | 1 | {} | {} | {} |", svc("fast@1")),
    Claim(
        "06_implementation.md", "| Быстрый путь + VAR-CE | 1 | {} | {} | {} |", svc("fast+var_ce@1")
    ),
    Claim(
        "04_diagnosis.md",
        "| Запросов без положительного в top-100 BM25 | {} из 2 058 (47,5 %) |",
        (Value(R1, ("results", "train", "outcomes", "no_positive_in_pool"), 0),),
    ),
)


# FC values are read only from frozen committed summaries; never rerun test inference.
FC_CONTRASTS = (
    "F1_fast_vs_zero_shot_hybrid",
    "F2_var_ce_vs_fast",
    "F3_global_fused_vs_fast",
)


def fc_contrast(name: str, job: str = "test") -> tuple[Value, ...]:
    root = ("result", "contrasts", name)
    source = f"final_cuda_v1/{job}.json"
    return (
        Value(source, (*root, "delta"), signed=True),
        Value(source, (*root, "interval_0.9833", 0), signed=True),
        Value(source, (*root, "interval_0.9833", 1), signed=True),
    )


FC_SHORT = "F1: {} [{}; {}]; F2: {} [{}; {}]; F3: {} [{}; {}]"
FC_VALUES = tuple(value for name in FC_CONTRASTS for value in fc_contrast(name))
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + label + " | {} | {} | {} |",
        tuple(
            Value("final_cuda_v1/test.json", ("result", "means", arm, metric))
            for metric in ("ndcg_at_10", "recall_at_10", "recall_at_100")
        ),
    )
    for arm, label in (
        ("e5_zero_shot_hybrid", "Гибрид без дообучения"),
        ("fast", "Быстрый путь"),
        ("var_ce", "VAR-CE"),
        ("global_fused", "Глобальное слияние"),
    )
)
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| **" + code + "** " + label + " | {} | {} | {} | [{}; {}] | {} / {} |",
        (
            Value("final_cuda_v1/test.json", ("result", "contrasts", name, "candidate")),
            Value("final_cuda_v1/test.json", ("result", "contrasts", name, "control")),
            *fc_contrast(name),
            *(
                Value(
                    "final_cuda_v1/test.json",
                    ("result", "contrasts", name, "gains_regressions_unchanged", i),
                    0,
                )
                for i in (0, 1)
            ),
        ),
    )
    for name, code, label in (
        (FC_CONTRASTS[0], "F1", "Дообученный гибрид − гибрид без дообучения"),
        (FC_CONTRASTS[1], "F2", "VAR-CE − быстрый путь"),
        (FC_CONTRASTS[2], "F3", "Глобальное слияние − быстрый путь"),
    )
)
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + label + " | {} | {} | {} | [{}; {}] |",
        (
            Value(f"final_cuda_v1/{job}.json", ("result", "contrasts", FC_CONTRASTS[2], "control")),
            Value(
                f"final_cuda_v1/{job}.json", ("result", "contrasts", FC_CONTRASTS[2], "candidate")
            ),
            *fc_contrast(FC_CONTRASTS[2], job),
        ),
    )
    for job, label in (
        ("transfer_university", "University"),
        ("transfer_terms_of_service", "Terms of Service"),
        ("transfer_law", "Law"),
    )
)
CLAIMS += tuple(
    Claim(chapter, FC_SHORT, FC_VALUES)
    for chapter in ("00_abstract.md", "08_conclusion.md", "defense_qa_ru.md")
)
CLAIMS += (
    Claim(
        "appendix_a_experiment_log.md",
        "F1 {} [{}; {}]; F2 {} [{}; {}]; F3 {} [{}; {}] (98,33 %)",
        FC_VALUES,
    ),
    Claim(
        "defense_speech_ru.md",
        "Выигрыш глобального слияния против fast {}, 98,33-процентный интервал [{}; {}]",
        fc_contrast(FC_CONTRASTS[2]),
    ),
)


CLAIMS += tuple(
    Claim(
        chapter,
        "nDCG@10 составил {} для гибрида без дообучения, {} для быстрого пути, "
        "{} для VAR-CE и {} для глобального слияния",
        tuple(
            Value("final_cuda_v1/test.json", ("result", "means", arm, "ndcg_at_10"))
            for arm in ("e5_zero_shot_hybrid", "fast", "var_ce", "global_fused")
        ),
    )
    for chapter in ("00_abstract.md", "08_conclusion.md", "defense_qa_ru.md")
)
CLAIMS += (
    Claim(
        "07_results.md",
        "Описательно на валидации: F1 {}; F2 {}; F3 {}",
        tuple(
            Value(
                "final_cuda_v1/validation.json", ("result", "contrasts", name, "delta"), signed=True
            )
            for name in FC_CONTRASTS
        ),
    ),
)


GFL = "global_latency_v1.json"
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + label + " | {} | {} | {} | {} | {} | {} |",
        (
            Value(GFL, ("summary", "methods", mode, "quality", "ndcg_at_10")),
            *(
                Value(GFL, ("summary", "methods", mode, "latency", stat), 2)
                for stat in ("mean_ms", "p50_ms", "p95_ms")
            ),
            Value(GFL, ("summary", "methods", mode, "sequential_requests_per_second"), 2),
            Value(GFL, ("summary", "methods", mode, "mean_pairs"), 2),
        ),
    )
    for mode, label in (
        ("fast", "Быстрый путь"),
        ("full_ce", "Чистое полное CE"),
        ("var_ce", "VAR-CE"),
        ("family_router", "Роутер по семьям"),
        ("density_rule", "Правило плотности"),
        ("global_fused", "Глобальное слияние"),
    )
)
GFL_TIMES = tuple(
    Value(GFL, ("summary", "methods", "global_fused", "latency", stat), 0)
    for stat in ("p50_ms", "p95_ms")
)
CLAIMS += tuple(
    Claim(chapter, "p50/p95 глобального пути составили {}/{} мс", GFL_TIMES)
    for chapter in ("00_abstract.md", "08_conclusion.md", "defense_qa_ru.md")
)
CLAIMS += (Claim("defense_speech_ru.md", "его p50/p95 в GFL1 — {}/{} мс", GFL_TIMES),)


FC_ERRORS = "fc_error_analysis_v1.json"
ERROR_STATS = ("gains_regressions_unchanged",)
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + label + " | {} | {} | {} | {} | {} / {} / {} |",
        (
            Value(FC_ERRORS, ("jobs", job, "overall", "queries"), 0),
            Value(FC_ERRORS, ("jobs", job, "overall", "fast")),
            Value(FC_ERRORS, ("jobs", job, "overall", "global_fused")),
            Value(FC_ERRORS, ("jobs", job, "overall", "delta"), signed=True),
            *(Value(FC_ERRORS, ("jobs", job, "overall", *ERROR_STATS, i), 0) for i in range(3)),
        ),
    )
    for job, label in (
        ("test", "Company test"),
        ("validation", "Company validation"),
        ("transfer_university", "University"),
        ("transfer_terms_of_service", "Terms of Service"),
        ("transfer_law", "Law"),
    )
)
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + label + " | {} | {} | {} | {} | {} | {} / {} / {} |",
        (
            Value(FC_ERRORS, ("jobs", "test", "opportunity_slices", bucket, "queries"), 0),
            *(
                Value(FC_ERRORS, ("jobs", "test", "opportunity_slices", bucket, key))
                for key in ("fast", "global_fused")
            ),
            *(
                Value(FC_ERRORS, ("jobs", "test", "opportunity_slices", bucket, key), signed=True)
                for key in ("delta", "contribution_to_overall_mean")
            ),
            *(
                Value(FC_ERRORS, ("jobs", "test", "opportunity_slices", bucket, *ERROR_STATS, i), 0)
                for i in range(3)
            ),
        ),
    )
    for bucket, label in (
        ("no_judged_positive_in_head", "Нет положительного в top100"),
        ("judged_positive_only_below_10", "Положительный только на 11–100"),
        ("judged_positive_in_top10", "Положительный уже в top10"),
    )
)
CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + role + " | {} | " + category + " | {} → {} | {} → {} | {} |",
        (
            *(
                Value(FC_ERRORS, ("jobs", "test", "examples", key, i, field), 0)
                for field in ("query_id", "fast_first_positive", "global_first_positive")
            ),
            *(
                Value(FC_ERRORS, ("jobs", "test", "examples", key, i, field))
                for field in ("fast", "global_fused")
            ),
            Value(FC_ERRORS, ("jobs", "test", "examples", key, i, "delta"), signed=True),
        ),
    )
    for key, i, role, category in (
        ("largest_gains", 0, "Улучшение", "Исключения"),
        ("largest_gains", 1, "Улучшение", "Неявное время"),
        ("largest_regressions", 0, "Ухудшение", "Неявное время"),
        ("largest_regressions", 1, "Ухудшение", "Неявное время"),
    )
)
CLAIMS += (
    Claim(
        "07_results.md",
        "| Нет в пуле | {} | Изменения содержания | нет → нет | {} → {} | {} |",
        (
            Value(FC_ERRORS, ("jobs", "test", "examples", "first_pool_miss", 0, "query_id"), 0),
            *(
                Value(FC_ERRORS, ("jobs", "test", "examples", "first_pool_miss", 0, key))
                for key in ("fast", "global_fused")
            ),
            Value(
                FC_ERRORS, ("jobs", "test", "examples", "first_pool_miss", 0, "delta"), signed=True
            ),
        ),
    ),
    Claim(
        "07_results.md",
        "средняя Δ исторических вопросов {}, неявного времени {}",
        tuple(
            Value(FC_ERRORS, ("jobs", "test", "category_slices", category, "delta"), signed=True)
            for category in ("historical", "implicit_time")
        ),
    ),
    Claim(
        "07_results.md",
        "head100 равен {}",
        (Value(FC_ERRORS, ("jobs", "test", "overall", "pool_ceiling")),),
    ),
    Claim(
        "07_results.md",
        "Вклад улучшений {}, ухудшений {}, суммарная Δ {}",
        tuple(
            Value(FC_ERRORS, ("jobs", "test", "overall", key), signed=True)
            for key in (
                "gain_contribution_to_overall_mean",
                "loss_contribution_to_overall_mean",
                "delta",
            )
        ),
    ),
    Claim(
        "07_results.md",
        "Исправлены {} запросов с нулевой исходной nDCG; у {} исчезает",
        tuple(
            Value(FC_ERRORS, ("jobs", "test", "overall", key), 0)
            for key in ("recovered_zero_ndcg", "lost_all_top10_judged_positives")
        ),
    ),
)


NC13_API = "nc13_api_v1.json"


def api_quality(method: str) -> Value:
    return Value(NC13_API, ("analysis", "policies", method, "ndcg_at_10"), 6)


def api_cost(method: str, field: str, digits: int = 2) -> Value:
    return Value(NC13_API, ("methods", f"{method}_c1", field), digits)


CLAIMS += tuple(
    Claim(
        "07_results.md",
        "| " + label + " | {} | {} | {} | {} |",
        (
            api_quality(method),
            api_cost(method, "mean_ce_pairs", 2 if method == "var_ce" else 0),
            api_cost(method, "p50_ms"),
            api_cost(method, "p95_ms"),
        ),
    )
    for method, label in (
        ("fast", "Fast"),
        ("global_fused", "Global fusion"),
        ("var_ce", "VAR-CE"),
        ("adaptive", "Adaptive"),
        ("margin_rule", "Margin rule"),
        ("random_route", "Random route"),
    )
)
CLAIMS += (
    Claim(
        "07_results.md",
        "контраст равен {}, 95% групповой интервал [{}; {}]",
        tuple(
            Value(
                NC13_API,
                ("analysis", "primary_adaptive_minus_same_fraction_random", *key),
                6,
                signed=True,
            )
            for key in (("delta",), ("interval", 0), ("interval", 1))
        ),
    ),
    Claim(
        "00_abstract.md",
        "nDCG@10 {}, в среднем {} CE-пар и p50/p95 {}/{} мс",
        (
            api_quality("adaptive"),
            api_cost("adaptive", "mean_ce_pairs", 0),
            api_cost("adaptive", "p50_ms"),
            api_cost("adaptive", "p95_ms"),
        ),
    ),
    Claim(
        "08_conclusion.md",
        "{} CE-пар в среднем при nDCG@10 {}; для global fusion — {} пар и {}.",
        (
            api_cost("adaptive", "mean_ce_pairs", 0),
            api_quality("adaptive"),
            api_cost("global_fused", "mean_ce_pairs", 0),
            api_quality("global_fused"),
        ),
    ),
    Claim(
        "defense_speech_ru.md",
        "HTTP p50/p95 {}/{} мс",
        (api_cost("adaptive", "p50_ms"), api_cost("adaptive", "p95_ms")),
    ),
)


def lookup(data, path: Sequence):
    for key in path:
        data = data[key]
    return data


def fmt(number: float, value: Value) -> str:
    number *= value.scale
    text = f"{number:+.{value.digits}f}" if value.signed else f"{number:.{value.digits}f}"
    return text.replace("-", "−").replace(".", ",")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def render(claim: Claim, results: Path = RESULTS) -> str:
    cache: dict[str, dict] = {}
    parts = []
    for value in claim.values:
        data = cache.setdefault(value.file, json.loads((results / value.file).read_text()))
        parts.append(fmt(lookup(data, value.path), value))
    return claim.template.format(*parts)


def check(
    claims: Sequence[Claim] = CLAIMS, thesis: Path = THESIS, results: Path = RESULTS
) -> list[str]:
    texts: dict[str, str] = {}
    failures = []
    for claim in claims:
        text = texts.setdefault(claim.chapter, normalise((thesis / claim.chapter).read_text()))
        expected = render(claim, results)
        if normalise(expected) not in text:
            failures.append(f"{claim.chapter}: expected «{expected}»")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    failures = check()
    for failure in failures:
        print("MISMATCH", failure)
    print(f"{len(CLAIMS) - len(failures)} of {len(CLAIMS)} claims match the aggregates")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
