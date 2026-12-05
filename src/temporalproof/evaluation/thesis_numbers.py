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
