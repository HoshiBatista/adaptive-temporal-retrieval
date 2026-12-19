# NC19–NC23: итог пяти исследовательских направлений

19 декабря 2026 года. Выполнены пять последовательных направлений из
[согласованного плана](nc19_research_sequence_ru.md). Это завершённый цикл
development-исследований, а не утверждение, что положительная гипотеза ASTR,
новизна для всей области или все требования диплома уже доказаны.

## Что проверили и что получили

| Направление | Проверка | Результат и граница вывода |
|---|---|---|
| 1. Контракт роутера, NC19 | Факторный контроль known/unknown insertion × top100/top300 при одинаковом сервисном score-контракте | Все три скорректированных интервала включают ноль. Отдельная причина изменения качества не установлена; фактическое число deep calls различается между вариантами. |
| 2. Источники вариативности, NC20 | Пять фиксированных траекторий: reference, два optimizer seed, два mining seed | Все четыре primary 98,75% интервала включают ноль. Descriptive SD hybrid: optimizer 0,000484, mining 0,001140. Это не оценка популяционной дисперсии и не доказательство стабильности полного обучения. |
| 3. Происхождение негативов, NC21v2 | Source-record против non-record с matching по base cosine/длине, одинаковым числом уникальных негативов и общими остальными негативами | Source лучше other для dense на 0,037227 nDCG@10; заданный other−source 97,5% CI [−0,053116; −0,022508]. Для hybrid Δother−source −0,001464 [−0,012403; +0,008664]: преимущество не установлено. |
| 4. Защита от отрицательного переноса, NC22 | Один заранее заданный base-anchor λ=1 против reference, без подбора по внешнему качеству | На известном KOdev Δ +0,004536, 97,5% CI [+0,000947; +0,008289]. На Company Δ −0,003770 [−0,008979; +0,000958]: сохранение качества и NI не установлены. |
| 5. Современные источники и reference, NC23 | Фактический аудит доступности/схем и доступный pinned TimelyRAG auto-path | Auto−native-base −0,041659, 95% CI [−0,057922; −0,025988]. Все 818 known/unknown ranking-parity проверок проходят, oracle по реальным labels запрещён. Полные Q-TIE/TempRetriever реплики не выполнены из-за проверенных source blockers. |

Подробности: [NC19](nc19_contract_report_ru.md), [NC20](nc20_encoder_report_ru.md),
[NC21v2](nc21_encoder_report_ru.md), [NC22](nc22_encoder_report_ru.md),
[NC23 reference](nc23_reference_report_ru.md), [аудит источников](nc23_source_audit_ru.md).

## Условия экспериментов

NC20–22 — восемь новых GPU-fit jobs: пять seed-контролей, два matched-negative
варианта, один anchored вариант. Каждый стартовал с одного pinned E5-small,
выполнил ровно 128 AdamW updates и оценивался по последнему состоянию; это короткие
пилоты, не повтор прежнего трёхэпохового FC. Одна RTX 5060 Ti 16 GB, FP32/eager,
TF32 off, модели последовательно. Малые CPU/source-аудиты могли идти параллельно:
время работы не объявляется изолированным latency benchmark. Для NC22 отдельно
собраны два checkpoint на известном KOdev, 592 запроса / 375 групп.

Обучение использует только model-fit данные: базово 1241 запрос. Score Company:
409 запросов / 399 групп. NC21v2 после pre-fit alias-аудита использует общую
поддержку 1028 запросов / 997 групп / 2568 query-positive examples. До fitting
симметрично удалены 38 queries с несовпадающей уникальностью негативов. Ни один
NC21v1 model не обучался; старые планы и кэши сохранены. Matching не контролирует
все возможные различия трудности; source-record связь не равна valid-time gold,
а unjudged негатив не обязательно нерелевантен. Перестановка mining также может
менять padding и потребление dropout RNG.

NC19: 409 router-fit против 408 score запросов / 399 групп, без нового neural
collection. Разделение group-disjoint в соответствующей задаче проверяется
replay. Все score-когорты ранее наблюдались и остаются development. Резерв
Ko-StrategyQA 2216 запросов / 1370 групп не использован для neural outcomes.
Сохранённые rank decisions предшествуют новому score-gold анализу; исходы
дорогого этапа и test labels не являются inference features.

Anchor улучшает KO относительно короткого unregularized reference, однако его
0,684956 ниже исторического zero-shot 0,687517. Превосходство над zero-shot,
устранение negative transfer, перенос на TEMPO и устойчивость к другим seeds
этой проверкой не установлены. CI, включающий ноль, не доказывает NI.

Native reference использует insertion proxy и native reverse-NumPy ties;
его base 0,308215 нельзя напрямую сравнивать с ID-ascending RRF 0,309585.
Это code-path control при наших backbone/split/full-qrel метриках, не
воспроизведение whole-paper score и не проверка document-valid-time.

## Источники и оставшиеся ограничения

По проверенным адресам Q-TIE API вернул 404, TempRetriever repository оказался
пустым, Nobel mirror endpoint вернул 401. Это наблюдения конкретных URL на дату
аудита, не утверждение об отсутствии всех альтернативных источников. Доступный
TDBench имеет projected correct/incorrect rows, но требует отдельной проверки
прав, mapping, splits и evaluator для evidence retrieval. В Git записаны только
schema/aggregates; медицинские records, имена и текст не публиковались.

Native applicability gate остаётся открытым. Нет независимого temporal-validity
результата, нового финального теста или доказательства преимущества обучаемого
роутера. Практический допуск NI и требования вуза пользователь ещё не определял.
Их нельзя придумывать или выбирать по уже наблюдённым интервалам.

## Проверка и воспроизведение

Каждый из пяти анализов прошёл полный CPU replay локальных inputs, source/config
pins, сохранённых решений или embeddings→ranks, исходных qrels и paired group CI.
NC23 дополнительно проверяет оригинальный reviewed auto-path до oracle boundary.
Команды ниже требуют сохранённых ignored inputs/weights; Git сам их не содержит.
Они проверяют готовые результаты и не запускают новое обучение.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc19_contract.py verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/analyze_nc20_encoder.py 20 --verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc21_controlled.py verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/collect_nc22_external.py verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc23_reference.py verify
.venv/bin/python experiments/audit_nc23_methods.py --verify
```

В диплом добавлены разделы 6.24–6.28, таблицы 6.37–6.41, рисунок 6.12,
библиографические источники 63–64; обновлены выводы, вклад, доклад и слайды.
79 прежних числовых guards сохраняются; новые результаты проверяются своими
experiment replay, а не объявляются дополнительно зарегистрированными guards.

Следующий осмысленный шаг — вместе с руководителем зафиксировать защищаемую
формулировку вклада и практический сценарий. Новые confirmatory запуски требуют
отдельного протокола и выполнения gates. Автоматической GPU-очереди нет.

Финальная полная проверка: `.venv/bin/pytest -q` — 747 passed, 6 optional skips,
один прежний SQLAlchemy warning. Все 79 прежних числовых guards проходят;
структурные ссылки: 70 разделов, 52 captioned tables, 12 figures, 0 problems.
Ruff lint проверяет все Python files; единственный formatter-only exclude в
`.ruff.toml` сохраняет checksum-pinned NC19 runner: форматтер хочет лишь соединить
две соседние строки warning. Код, protocol и hashes этого выполненного опыта
не изменены. Новые эксперименты следует форматировать до фиксации протокола.

Свежая сборка `artifacts/thesis_nc23_v1`: DOCX/HTML диплома и PPTX/offline HTML
презентации, 17 слайдов. DOCX: 2229 paragraphs, 53 tables, 12 media files.
Доклад: 1008 слов, расчётно 7,75–9,16 минуты; живой хронометраж не выполнялся.
Manifest: `experiments/results/nc23_thesis_build_v1.json`. Структурный/source replay
не заменяет просмотр в Office, окончательную пагинацию, PDF или шаблон вуза.
