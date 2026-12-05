"""FC-F: render the thesis text for the frozen FC comparison from its committed summaries.

Reads `experiments/results/final_cuda_v1/{test,validation,transfer_*}.json` (copied by step 4
of `docs/final_cuda_runbook_ru.md`), checks that they are the frozen non-smoke runs, and
writes Markdown fragments for section 6.6, the abstract, the conclusion, Appendix A and the
defense slide. Statistical verdicts follow the frozen decision rule in
`docs/final_cuda_protocol.md`. Editorial interpretations were bounded after FC completion
(2026-12-05): significance versus fast does not establish superiority versus VAR, and
prospective power is not an upper confidence bound on the observed effect.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from temporalproof.data.source import sha256_file

LEVEL_KEY = "interval_0.9833"
TEST_QUERIES, TEST_GROUPS = 447, 435
DOMAINS = {
    "transfer_university": "University",
    "transfer_terms_of_service": "Terms of Service",
    "transfer_law": "Law",
}
CONTRASTS = {
    "F1_fast_vs_zero_shot_hybrid": ("F1", "Дообученный гибрид − гибрид без дообучения"),
    "F2_var_ce_vs_fast": ("F2", "VAR-CE − быстрый путь"),
    "F3_global_fused_vs_fast": ("F3", "Глобальное слияние − быстрый путь"),
}
FROZEN = {"alpha": 0.25, "tau": 0.5, "head_depth": 100, "seed": 1729, "family_size": 3}
PROTOCOL = Path("docs/final_cuda_protocol.md")
POWER = Path("experiments/results/fc_power_v1.json")

# Editorial readings, revised after FC; frozen verdict rule unchanged.
# Order: confirmed, not established, harm established.
READINGS = {
    "F1": (
        "Выигрыш дообучения быстрого этапа подтверждён в замороженном тестовом сравнении.",
        "Выигрыш дообучения на тесте не установлен; вывод ограничен наблюдаемым интервалом. "
        "Предварительная мощность при выбранной альтернативе составляла около {power}.",
        "На этой тестовой выборке дообученный гибрид хуже гибрида без дообучения.",
    ),
    "F2": (
        "Выигрыш VAR-CE против быстрого пути подтверждён на этой тестовой выборке.",
        "Выигрыш VAR-CE на тесте не установлен: интервал включает ноль. Это не доказывает "
        "отсутствие эффекта или эквивалентность. Post-hoc объединение доменов переноса "
        "отвечает на отдельный вопрос и не заменяет тестовый вывод (раздел 6.12).",
        "На этой тестовой выборке VAR-CE хуже быстрого пути; вывод не переносится "
        "автоматически на другие домены.",
    ),
    "F3": (
        "Выигрыш глобального слияния против быстрого пути подтверждён на тесте. "
        "Прямое статистическое превосходство над VAR-CE этим контрастом не проверялось.",
        "Выигрыш глобального слияния на тесте не установлен. Границы эффекта описывает "
        "наблюдаемый доверительный интервал; предварительная мощность при +0,025 "
        "не задаёт верхнюю границу истинного эффекта.",
        "На этой тестовой выборке глобальное слияние хуже быстрого пути.",
    ),
}


def num(value: float, digits: int = 4, signed: bool = False) -> str:
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace("-", "−").replace(".", ",")


def interval(bounds: Sequence[float]) -> str:
    return f"[{num(bounds[0], signed=True)}; {num(bounds[1], signed=True)}]"


def verdict(bounds: Sequence[float]) -> int:
    """0 = confirmed (lower > 0), 1 = not established, 2 = harm established (upper < 0)."""
    if bounds[0] > 0:
        return 0
    return 2 if bounds[1] < 0 else 1


VERDICT_WORDS = ("подтверждён", "не установлен", "ухудшение установлено")


def check(summary: dict, job: str) -> list[str]:
    problems = []
    if summary.get("job") != job.replace("transfer_", "transfer:"):
        problems.append(f"{job}: job field is {summary.get('job')!r}")
    if summary.get("smoke"):
        problems.append(f"{job}: smoke run")
    config = summary.get("config", {})
    for key, value in FROZEN.items():
        if config.get(key) != value:
            problems.append(f"{job}: config {key}={config.get(key)!r}, frozen {value!r}")
    if job == "test":
        result = summary["result"]
        if not summary.get("primary"):
            problems.append("test: not marked primary")
        if (result["query_count"], result["group_count"]) != (TEST_QUERIES, TEST_GROUPS):
            problems.append(
                f"test: {result['query_count']} queries / {result['group_count']} groups"
            )
    return problems


# Which pre-computed power each reading quotes (labels in fc_power_v1.json).
POWER_LABEL = {
    "F1_fast_vs_zero_shot_hybrid": "validation estimate",
    "F2_var_ce_vs_fast": "pooled transfer (VAR-M)",
    "F3_global_fused_vs_fast": "N1 outer",
}


def power_of(power: dict, name: str) -> str:
    return num(power["contrasts"][name]["power"][POWER_LABEL[name]], 2)


def render(summaries: dict, power: dict) -> str:
    test = summaries["test"]["result"]
    lines = ["## 6.6 — результаты FC", ""]
    lines += [
        f"**Результаты** ({TEST_QUERIES} запросов, {TEST_GROUPS} групп, nDCG@10):",
        "",
        "| Контраст | Кандидат | Контроль | Δ | 98,33 % ДИ | Улучш. / ухудш. | Вывод |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    readings = []
    for name, (code, label) in CONTRASTS.items():
        c = test["contrasts"][name]
        v = verdict(c[LEVEL_KEY])
        gains, regressions, _ = c["gains_regressions_unchanged"]
        lines.append(
            f"| **{code}** {label} | {num(c['candidate'])} | {num(c['control'])} | "
            f"{num(c['delta'], signed=True)} | {interval(c[LEVEL_KEY])} | {gains} / {regressions} "
            f"| {VERDICT_WORDS[v]} |"
        )
        readings.append(f"- **{code}:** " + READINGS[code][v].format(power=power_of(power, name)))
    lines += [
        "",
        "**Чтение результатов (редакционное уточнение после FC; правило решений сохранено):**",
        "",
        *readings,
        "",
    ]

    lines += [
        "**Вторично: глобальное слияние на доменах переноса** (семейство G, 98,33 %):",
        "",
        "| Домен | Быстрый путь | Глобальное слияние | Δ | 98,33 % ДИ | Вывод |",
        "|---|---:|---:|---:|---|---|",
    ]
    transfers = 0
    for job, domain in DOMAINS.items():
        c = summaries[job]["result"]["contrasts"]["F3_global_fused_vs_fast"]
        v = verdict(c[LEVEL_KEY])
        transfers += v == 0
        word = ("переносится", "не установлен", "ухудшение установлено")[v]
        lines.append(
            f"| {domain} | {num(c['control'])} | {num(c['candidate'])} | "
            f"{num(c['delta'], signed=True)} | {interval(c[LEVEL_KEY])} | {word} |"
        )
    val = summaries["validation"]["result"]["contrasts"]
    lines += [
        "",
        f"Глобальное слияние переносится на {transfers} из 3 доменов. Описательно на валидации: "
        + "; ".join(f"{CONTRASTS[n][0]} {num(val[n]['delta'], signed=True)}" for n in CONTRASTS)
        + " (повторно использованная валидация, не независимое подтверждение).",
        "",
    ]

    f1, f2, f3 = (test["contrasts"][n] for n in CONTRASTS)
    words = [VERDICT_WORDS[verdict(c[LEVEL_KEY])] for c in (f1, f2, f3)]
    short = "; ".join(
        f"{code} {num(c['delta'], signed=True)} {interval(c[LEVEL_KEY])}, {word}"
        for code, c, word in zip(("F1", "F2", "F3"), (f1, f2, f3), words, strict=True)
    )
    en_words = ("confirmed", "not established", "harm established")
    short_en = "; ".join(
        f"{CONTRASTS[n][0]} {test['contrasts'][n]['delta']:+.4f}, "
        f"{en_words[verdict(test['contrasts'][n][LEVEL_KEY])]}"
        for n in CONTRASTS
    )
    lines += [
        "## Аннотация (RU), краткая сводка",
        "",
        f"Итоговое однократное сравнение на отложенной тестовой выборке (447 запросов): {short}.",
        "",
        "## Abstract (EN), short summary",
        "",
        f"The single-use frozen test comparison (447 queries): {short_en}.",
        "",
        "## Заключение, пункт о FC",
        "",
        f"Итоговое сравнение на test447: {short}. "
        + " ".join(r.split(":** ", 1)[1] for r in readings),
        "",
        "## Приложение А, строка FC",
        "",
        "| FC | Итоговое сравнение: fast, VAR-CE, глобальное слияние | test (447) + transfer + val "
        f"| F1 {num(f1['delta'], signed=True)}, F2 {num(f2['delta'], signed=True)}, "
        f"F3 {num(f3['delta'], signed=True)} | {', '.join(words)} |",
        "",
        "## Слайд «Итоговое сравнение», строки таблицы",
        "",
    ]
    for name, (_code, label) in CONTRASTS.items():
        c = test["contrasts"][name]
        lines.append(
            f"<tr><td>{label}</td><td>{num(c['delta'], signed=True)} {interval(c[LEVEL_KEY])}</td>"
            f"<td>{VERDICT_WORDS[verdict(c[LEVEL_KEY])]}</td></tr>"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("experiments/results/final_cuda_v1")
    )
    parser.add_argument("--output", type=Path, required=True, help="new Markdown path")
    args = parser.parse_args(argv)
    jobs = ["test", "validation", *DOMAINS]
    summaries = {job: json.loads((args.results_dir / f"{job}.json").read_text()) for job in jobs}
    problems = [p for job in jobs for p in check(summaries[job], job)]
    protocol = sha256_file(PROTOCOL)
    if summaries["test"].get("protocol_sha256") != protocol:
        problems.append("test: protocol_sha256 differs from the current protocol file")
    if problems:
        raise SystemExit("refusing to render:\n" + "\n".join(problems))
    text = render(summaries, json.loads(POWER.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
