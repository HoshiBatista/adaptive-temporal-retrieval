# NC8: усиление исследовательской части — выполненные проверки

Дата: 2026-12-10. Пользователь разрешил все пять направлений из
[протокола](nc8_evidence_strengthening_protocol.md). Это начало нового цикла,
а не утверждение, что внешняя оценка и все исследования завершены.

## 1. Доступность внешних данных и временная постановка

Снимок источников, revisions, размеров и SHA256:
[`nc8_source_audit_v1.json`](../experiments/results/nc8_source_audit_v1.json).
Загружены только публичные metadata/cards и отдельные исходники. Чужой код не исполнялся.
Защищённые строки TempRAGEval и зарезервированные запросы TEMPO не открывались.

| Источник | Что действительно установлено | Что мешает эксперименту |
|---|---|---|
| TempRAGEval / MRAG | Card Apache-2.0, код MIT; up to two gold evidence sentences; официальный корпус ATLAS enwiki-dec2021, 33.1M chunks | CSV требует одобренного доступа: HTTP401. Реальная схема и строки не проверены. Полного корпуса локально нет |
| TEMPO | Проверен pinned evaluator: удаление `negative_ids` перед top1000; есть детерминированные retrieval-метрики | Лицензия кода отдельно не установлена; права исходных StackExchange материалов требуют учёта. Нужны overlap/group audit и parity |
| Временная валидность | Existing Company insertion time не равно event/valid time; evidence sentences и temporal intent тоже не устанавливают интервалы применимости | Ни один новый набор пока не подтверждён как готовый benchmark нативной valid-time применимости |

MRAG `utils.eval_recall` считает first-hit success@K: долю запросов хотя бы с одним
попаданием. Это не наш Recall@K = доля найденных релевантных документов. При переносе
нужно сохранить оба названия и знаменателя; без полного corpus/qrels нельзя выдать
обычный nDCG за официальный результат. Пустой `time_relation` исключается по README.
Семантика извлечена из pinned кода, реальная CSV-схема остаётся TBD.

В TEMPO `negative_ids` — часть офлайн-протокола, не признаки для online router.
Для внешнего сравнения нужны два явно разделённых режима: полный корпус как основная
развёртываемая постановка и официальный masked diagnostic. Judge-based temporal
precision/relevance/coverage не воспроизводятся без фиксированного judge/prompt.
ID-overlap recall сам по себе не доказывает правильную историческую применимость.

Источники: [MRAG](https://github.com/siyue-zhang/MRAG),
[TempRAGEval](https://huggingface.co/datasets/siyue/TempRAGEval),
[TEMPO](https://github.com/tempo-bench/Tempo).
Raw snapshots остаются в ignored `artifacts/research_nc8_20261210`.

## 2. Стабильность целевой переменной роутера

Выполнен CPU-анализ уже сохранённых train-only исходов N1 и NC7; новой inference нет.
Для 815 одинаковых запросов сравнивались gain = global_fused nDCG10 − fast nDCG10.
Знак совпадает в 81,23% случаев, среднее абсолютное изменение gain — 0,04930,
корреляция — 0,73982. Среди 308 запросов с ненулевым gain в обеих процедурах у 28
знак меняется на противоположный. Полная таблица включает также переходы через ноль.

Меньшие fits: 1221/1241/1244 запроса, большие: 1647/1654. Менялись одновременно состав,
размер, E5 candidate pools и CE weights. Поэтому это свидетельство нестабильности
training targets, **не причинное доказательство эффекта размера обучения**.
Это может объяснять часть трудности роутинга, но само по себе её не объясняет полностью.

Следующий контролируемый тест описан в [NC8-C](nc8_ce_size_protocol.md): фиксированные
E5/fast pools и 409 score queries, шесть новых CE на 400/800 train queries, три
label-free порядка отбора групп. Общий полный reference на 1241 queries переиспользуется.
Не считать шесть сравнений независимыми репликациями полного pipeline.

## 3. Сопоставимые baselines

| Оценка | Состояние | Условия честного продолжения |
|---|---|---|
| Company: BM25/dense/hybrid/full CE/global fusion/simple/learned router | Измерялись; FC и N1/NC7 имеют разные роли, fits и pools | Не собирать одну «лидерборд» таблицу из несовместимых этапов; использовать парные строки одного frozen прогона |
| Company: official TimelyRAG baseline | Частичное локальное воспроизведение есть; полного официального score replication нет | Проверить corpus/cutoffs/tokenizer/evaluator перед заявлением parity |
| TEMPO English: zero-shot multilingual E5 против Company-finetuned E5 | TBD в новом внешнем протоколе | Явный language/domain control; одинаковый corpus и qrels; общий frozen top300 и CE head100 для reranking comparisons |
| TEMPO: BM25, hybrid, fixed CE, global fusion, простые и learned routing controls | Новый reserved test TBD | Top-k, truncation, weights, feature availability, group boundary и contrast family фиксировать до score access |
| TempRAGEval: MRAG/reference и наши compact baselines | TBD | Доступ, полный corpus/evidence mapping, success@K parity; наш компактный прогон не выдавать за MRAG full reproduction |

Исторический FC test447 не перезапускается. Iota10 и Law35 — уже development/audit;
history/hsm/politics — только кандидаты, их независимость ещё не установлена.

## 4. Проспективная статистическая чувствительность

Использованы старые development global-minus-fast deltas для 1223 уникальных запросов,
1197 групп из трёх непересекающихся outer blocks. Cluster-robust SE = 0,003897.
Нормальная аппроксимация: power 0,8, двусторонняя family-wise alpha 0,05, две гипотезы.
Иллюстративно для эффектов 0,005 / 0,01 / 0,02 нужно около 6911 / 1728 / 432 групп.
Для 150 / 300 групп минимально различимый эффект около 0,03394 / 0,02400.

Это сценарии на development variance: внешний benchmark может иметь иную дисперсию,
зависимость и эффект. Они не доказывают, что любой маленький набор бесполезен.
Не выбирать non-inferiority margin по результатам final test; practically meaningful
margin и primary family пока не заморожены. NC7 интервалы через ноль не доказывают
эквивалентность.

Расчёты: [`nc8_saved_diagnostics_v1.json`](../experiments/results/nc8_saved_diagnostics_v1.json).
Воспроизведение без inference, на имеющихся локальных артефактах:

```bash
uv run python experiments/nc8_saved_diagnostics.py --output /tmp/nc8_saved_replay.json
```

## Остаток работы

1. Завершить NC8-C и проверить hashes/CPU replay, экспортировать все шесть направлений.
   Выполнено: [результаты NC8-C](nc8_ce_size_results.md), шесть успешных CUDA-прогонов,
   проверены hashes и полное CPU-воспроизведение. Ограничения сохраняются.
2. Установить доступ/rights и действительную схему подходящего внешнего набора;
   выделить audit vs final роли до чтения строк, проверить overlap и группы.
3. Определить frozen methods и budget/quality hypotheses по развитию, затем подтвердить
   evaluator parity и достаточность выборки до новой final inference.
4. Отдельно решить valid-time эксперимент: только опубликованные подходящие labels,
   либо честный вывод об ограниченности постановки. Синтетические unit tests не заменят benchmark.
5. Литературный novelty claim требует отдельного актуального обзора; выполненный аудит
   не устанавливает, что найден новый для всей области метод.

Дополнительно проверена [Re³, ACL2026](https://aclanthology.org/2026.acl-long.1180/)
и её обсуждение исторических запросов в limitations. Обновлён
[ближайший prior art](nc0_related_work_ru.md). Linked GitHub API вернул404; это
ограничение доступа/доступности, не доказательство отсутствия репозитория.
[`nc8_re3_access_v1.json`](../experiments/results/nc8_re3_access_v1.json) фиксирует
проверку. Новый benchmark Re² не скачивался и не считается проверенным по schema/rights.
