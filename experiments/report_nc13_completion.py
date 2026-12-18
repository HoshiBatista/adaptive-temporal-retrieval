"""Consolidate verified terminal evidence, preserving failed external status."""

import json
from pathlib import Path

import run_nc13_truncation as diagnostic
from run_nc10_external import publish

from temporalproof.data.source import sha256_file


def main():
    verified = json.loads(
        Path("experiments/results/nc13r_external_verification_v1.json").read_text()
    )
    terminal = verified["terminal"]
    if (
        sha256_file(Path("artifacts/nc13_external_safe_v1/status.json"))
        != verified["terminal_sha256"]
    ):
        raise ValueError("external terminal changed after replay")
    diagnostic.verify()
    diag = json.loads(diagnostic.EXPORT.read_text())
    api_path = Path("experiments/results/nc13_api_v1.json")
    if (
        sha256_file(api_path)
        != json.loads(Path("experiments/results/nc13_api_verification_v1.json").read_text())[
            "result_sha256"
        ]
    ):
        raise ValueError("API export changed after replay")
    domains = verified["checks"]["completed_domains_verified"]
    lines = [
        "# NC13: проверенные итоги продолжения",
        "",
        f"Внешняя оценка: `{terminal['state']}`. CPU-проверены домены: "
        + ", ".join(f"{name} ({d['queries']})" for name, d in domains.items())
        + ". Исходные неудачные попытки сохранены отдельно.",
        "BM25S/longest_first вариант; не полная репродукция official TEMPO или NC9.",
        "Переиспользованные embeddings и history проверялись по хешам; длительности",
        "этой очереди включают cache reuse, instrumentation и освобождение CUDA-кеша.",
        "Не считать их скоростью индексации с нуля или production latency.",
        "",
    ]
    if terminal["state"] == "finished":
        actual = Path("experiments/results/nc13r_external_v1.json")
        if sha256_file(actual) != verified["actual_result_sha256"]:
            raise ValueError("pooled export changed after replay")
        result = json.loads(actual.read_text())
        lines += [
            f"Полнота: {result['queries']} запросов / {result['groups']} групп.",
            "",
            "| Метод | nDCG@10 | Recall@10 | Recall@100 |",
            "|---|---:|---:|---:|",
        ]
        for method, row in result["means"].items():
            lines.append(
                f"|{method}|{row['ndcg_at_10']:.6f}|{row['recall_at_10']:.6f}|"
                f"{row['recall_at_100']:.6f}|"
            )
        lines += [
            "",
            "| Первичный контраст | Delta nDCG@10 | Скорректированный интервал | Вывод |",
            "|---|---:|---|---|",
        ]
        for name, row in result["primary_family"].items():
            lo, hi = row["interval"]
            verdict = (
                "Положительный эффект установлен"
                if lo > 0
                else "Отрицательный эффект установлен"
                if hi < 0
                else "Направление эффекта не установлено"
            )
            lines.append(f"|{name}|{row['delta']:+.6f}|[{lo:+.6f}; {hi:+.6f}]|{verdict}|")
        lines += [
            "",
            "Групповой bootstrap2000/1729, семейство из трёх сравнений; первичные",
            "интервалы98,333%. P3 сравнивает с random expectation при той же доле CE,",
            f"{result['router_fraction']:.4f}, а не при равном числе миллисекунд.",
        ]
        external_cell = (
            "Завершён и CPU-проверен:1101query/1097groups; "
            "BM25S/longest_first вариант, см. nc13_completed_report.md"
        )
        router_cell = (
            "P3 и скорректированный интервал опубликованы в nc13_completed_report.md; "
            "равные ms не проверялись"
        )
    else:
        lines += [
            "Полного pooled результата нет. Завершённые домены — описательные оценки;",
            f"причина остановки: `{terminal.get('error', 'unknown')}`. Автоповтора нет.",
        ]
        external_cell = (
            "Частичная terminal failed оценка; проверенные домены перечислены "
            "в nc13_completed_report.md"
        )
        router_cell = "Pooled P3 не получен; не объявлять superiority или equivalence"
    primary = diag["primary_head_tail_minus_head"]
    lines += [
        "",
        "## Отдельная диагностика длинных запросов",
        "",
        "24длинных history-запроса и8коротких контролей выбраны по hash/длине без",
        "outcome-based selection. History ранее наблюдался; это exploratory diagnostic.",
        "Кандидаты, tuned CE и document budget одинаковы; query head128 против64+tail64.",
        f"nDCG@10 head {diag['means']['head']:.6f}, head-tail {diag['means']['head_tail']:.6f}.",
        f"Delta {primary['delta']:+.6f},95%group CI {primary['interval']}.",
        f"Gains/regressions/ties: {primary['gains_regressions_ties']}.",
        "Короткие контроли совпали с исходными logits до1e-5; CPU replay проверил",
        "32запроса, scores→fusion→published gold metrics→групповой интервал.",
        "Это не изменение frozen external policy и не причинное доказательство",
        "языкового/domain эффекта. Различие бюджета обучения не проверялось здесь.",
        "",
        "## Уже завершённые независимые проверки",
        "",
        "[HTTP/API](nc13_gpu_and_api_report.md):1200реальных запросов, шесть методов,",
        "concurrency1/2. Adaptive minus same-rate random CI включает0; преимущество",
        "и non-inferiority не установлены. Измерение на повторно использованной validation.",
        "[Allocator pilot](nc13_allocator_report_ru.md):4096векторов bitwise equal",
        "при ограниченном резерве памяти. Не универсальная гарантия/уникальная причина драйвера.",
        "[Data audit](nc13_temporal_data_audit_ru.md):100реальных записей двух источников;",
        "native document-valid-time data gate остаётся открытым. Даты фактов не заменяют",
        "публичные relevance/validity labels редакций. Общая научная новизна не установлена.",
        "",
        "## Артефакты и воспроизведение",
        "",
        "- experiments/results/nc13r_external_verification_v1.json: терминальный статус и replay.",
        "- experiments/results/nc13_long_query_v1.json: измеренная отдельная диагностика.",
        "- experiments/run_nc13_truncation.py --verify: CPU replay с локальными traces/data.",
        "- docs/nc13_completion_protocol.md: порядок, caps, отмена и публикация.",
        "",
        "Raw данные/модели/трассы не входят в Git. Проверка не выполняет скрытых загрузок.",
        "Test447 не переоткрывался, модель/порог не выбирались по внешним исходам.",
    ]
    report = Path("docs/nc13_completed_report.md")
    report.write_text("\n".join(lines) + "\n")
    publish(report, "Consolidate verified NC13 external, runtime and query-retention evidence")
    matrix = Path("docs/thesis/evidence_matrix.md")
    rows = matrix.read_text().splitlines()
    for i, line in enumerate(rows):
        if line.startswith("| Новый независимый перенос |"):
            rows[i] = f"| Новый независимый перенос | NC13r external | {external_cell} |"
        elif line.startswith("| Внешний роутер против"):
            rows[i] = (
                "| Внешний роутер против random expectation той же доли CE | "
                f"NC13r external | {router_cell} |"
            )
    matrix.write_text("\n".join(rows) + "\n")
    publish(matrix, "Align claim matrix with CPU-verified terminal NC13 evidence")
    chapter = Path("docs/thesis/07_results.md")
    begin, end = "<!-- NC13_COMPLETION_BEGIN -->", "<!-- NC13_COMPLETION_END -->"
    text = chapter.read_text()
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError("thesis completion markers missing or ambiguous")
    prefix, remainder = text.split(begin)
    _, suffix = remainder.split(end)
    measured = (
        f"\nВнешняя оценка завершилась со статусом `{terminal['state']}`; "
        "проверенные домены и первичные контрасты приведены в "
        "[итоговом отчёте NC13](../nc13_completed_report.md).\n\n"
        "Отдельная exploratory диагностика history32 завершена и CPU-проверена: "
        f"head-tail minus head Δ{primary['delta']:+.6f},95%CI{primary['interval']}. "
        "Короткие контроли совпали с исходными logits до1e-5. "
        "Результат не изменяет frozen external policy и не является новым final test.\n"
    )
    chapter.write_text(prefix + begin + measured + end + suffix)
    publish(chapter, "Integrate measured terminal transfer and retention status into thesis")
    current = Path("docs/agent/CURRENT_STATUS.md")
    header = "# TemporalProof — verified project status and agent handoff\n"
    addition = (
        "\n### NC13 completion — verified terminal handoff\n\n"
        f"- External terminal `{terminal['state']}`; completed-domain CPU replay published.\n"
        "- Independent32query CUDA diagnostic and CPU replay completed; separate result commit.\n"
        "- Full1200request API result was already measured/replayed; not rerun by this queue.\n"
        "- See docs/nc13_completed_report.md for exact intervals and remaining data gates.\n"
        "- No retries or new GPU work queued. Publication state is recorded separately in\n"
        "  artifacts/nc13_safe_completion_v1/status.json; local commits do not imply a push.\n"
    )
    current.write_text(current.read_text().replace(header, header + addition, 1))
    publish(current, "Record verified terminal NC13 completion and remaining research limits")


if __name__ == "__main__":
    main()
