# NC9: данные для независимой проверки и временной диагностики

Проверено2026-12-10; все численности ниже получены без retrieval inference.

## TEMPO

Пользователь отдельно разрешил загрузку всех трёх доменов. Загружены9файлов,
1190718300байт; все размеры и SHA256 совпали с pinned manifest. Тексты вне Git.

| Домен | Документов | Запросов | Групп внутри домена |
|---|---:|---:|---:|
|history|356493|801|799|
|hsm|213818|150|150|
|politics|183394|150|149|

Всего753705документов,1101запрос,1097групп с учётом междоменной связи. Группы
определены существующим conservative policy: нормализация, числовые шаблоны,
char3 Jaccard>=.90, общие нормализованные свидетельства. Проверены Company,
Iota10/Law35 и160ранее просмотренных TimeQA audit questions. По этим правилам
0новых запросов попали в компоненты с прежними данными. Это структурная проверка,
а не доказательство отсутствия всех семантических пересечений или глобальной новизны данных.

Все gold/negative IDs разрешаются в соответствующих корпусах, step-parent IDs
совпадают с examples. Нативная схема документов: id/content, без valid/event/publication
полей. Число1097групп само по себе не доказывает мощность или временную применимость.
Qrels completeness не установлена. Никаких моделей по исходам этих доменов не выбирали.

[Экспорт](../experiments/results/nc9_tempo_audit_v1.json),
[доступ и grouping](nc9_external_plan.md), [протокол оценки](nc9_external_protocol.md).
Воспроизведение в новом checkout с теми же pinned файлами:
`uv run python experiments/audit_nc9_tempo.py`. Скрипт отказывается перезаписывать
существующие group plan/export; для replay нужен чистый набор выходных путей.

## TimeQA: что означают опубликованные labels

Ревизия38b05989070c1168b2bef3d5a2656afeeba763dc, human_annotated_train.json,
4064336байт; SHA256 закреплён в скрипте. Всего320статей; детерминированная выборка40
содержит160вопросов и178answer annotations. Во всех178случаях para ссылается на
существующий абзац и `paragraph[from:end] == answer`. Значит from/end — символьные
смещения, их нельзя читать как временные интервалы.

Схема article: index/type/link/questions/paras. Answer anchors можно использовать
для отдельного диагностического поиска абзаца, но полнота passage qrels не доказана.
Строгий exact-template rule после замены одного четырёхзначного года нашёл одну пару
вопросов с разными годами и непересекающимися answer paragraphs. Это ограничение
данного audit/rule, не утверждение, что в TimeQA вообще только одна временная пара.

[Экспорт](../experiments/results/nc9_timeqa_train_audit_v1.json),
[audit protocol](nc9_temporal_audit_protocol.md),
[вспомогательный year-ablation probe](nc9_timeqa_year_probe_protocol.md).
Нативные интервалы применимости документов в просмотренных записях не установлены.
Dev/test и остальные train файлы TimeQA не открывались.

## Другой кандидат и границы результата

[ChunQiuTR](https://github.com/xbdxwyh/ChunQiuTR), revision
392d6ec8d62de8256b3b45578f7b4484c22042ce: просмотрены metadata/README/LICENSE и
evaluator source, код не исполнялся. README описывает reign-month event keys,
interval-overlap supervision и chrono-near distractors. MIT относится к коду;
Wikisource/source-text rights отдельно описаны авторами. Строки benchmark не скачивались.
Event-time ключи не равны интервалам valid/transaction-time версионной базы знаний.

Источники: [TimeQA](https://github.com/wenhuchen/Time-Sensitive-QA),
[TEMPO dataset card](https://huggingface.co/datasets/tempo26/Tempo),
[ChunQiuTR](https://github.com/xbdxwyh/ChunQiuTR).
Raw snapshots хранятся в artifacts/research_nc9_20261210. Аудит улучшает обоснование
постановки; сам по себе не является измеренной temporal-applicability способностью.
