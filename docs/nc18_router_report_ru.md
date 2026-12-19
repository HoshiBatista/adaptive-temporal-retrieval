# NC18 — результаты проверки роутера и решение по дальнейшей работе

## Итог

Преимущество изученного обучаемого роутера **не установлено**. Найден конкретный
сдвиг входного контракта между историческим обучением и HTTP-сервисом; новые модели
обучены на признаках и targets точного сервиса, но первичные сравнения снова
не подтвердили преимущество. Новые модели не внедряются. Это ответ об изученных
политиках на данных development, а не доказательство бесполезности любой маршрутизации.

| Вопрос | Проверенный ответ |
|---|---|
| Есть ли gold/CE в inference features? | В проверенных traces используются19pre-CE features; маршруты предшествуют CE, gold открывается для offline targets/оценки |
| Разделены ли model fit, router fit и score? |1241/409/408official-train IDs, попарно непересекающиеся целые query groups |
| Одинаков ли старый обучающий и сервисный контракт? | Нет: known insertion/top100 против unknown insertion/top300; на тех же409IDs меняются184решения |
| Помогло ли обучение на точном контракте? | Новые фиксированные варианты не установили primary superiority; изолированный причинный эффект одной правки не измерен |
| Есть ли потенциал выбирать полезный CE? | Offline outcome oracle выше global; он использует gold и недоступен online |
| Сохраняет ли policy заданную долю бюджета? | Training quantile не является hard cap; nominal50% даёт227/408=55,64% на score |
| Есть ли реальная экономия времени? | Старый matched HTTP workload измерил25,76%меньше среднего wall time против global, при42%меньше CE pairs; сохранение качества не доказано |
| Подтверждено ли NI или внешнее преимущество? | Нет; margin/N/target population не обоснованы, зарезервированные2216queries не открывались |

## Протокол и происхождение

[Протокол](nc18_router_protocol.md), код и ID manifest зафиксированы в `5283a30`,
push завершился до нового GPU collection. Source collection тот же. Точные N1 E5/CE
weights, FP32/TF32off, query128/passage512/pair384 longest_first, query.strip и
service SearchEngine сохранены. Время40900CE pairs111,86с — длительность совместного
collection, не latency одной политики. Core/service/dependencies не менялись.

409router-fit queries из399groups и408score queries из399groups не пересекаются
с1241model-fit IDs. Обе query части уже имели историческую экспозицию: это
development, не новый независимый тест. Score ranks взяты из verified NC17 HTTPv2.
Новое обучение E5/CE не проводилось. Новые train targets рассчитывались по gold
только после neural ranks; в DomainIndex gold отсутствует.

Ridge(alpha1) обучен в трёх фиксированных вариантах: gain/full, gain/no-explicit-time,
gain+min(gain,0)/full. Imputation/scaling fit внутри пяти training group folds,
OOFscores калибруют thresholds nominal25/50/75%; итоговый fit только на409queries.
Нет HPO/выбора лучшего варианта по score408. Модели и все решения записаны до нового
score-gold evaluation; hash зафиксирован отдельным commit `01cdfbd`. Историческая
экспозиция score-части при этом не отменяется.

## Обнаруженный сдвиг контракта

Дополнительный **post-hoc label-free audit** сверил original prediction hashes,
training manifest и точное равенство router JSON с service policy. В исторических
features запрос имеет известную insertion date, sparse/dense/hybrid признаки
рассчитаны по top100. HTTP получает свободный текст без такой даты и считает их
по top300. Это также меняет entropy, число insertion days и text diversity.

На одних409training IDs неизменная старая модель выбирает deep99раз по историческим
features и271раз по service features;184решения переворачиваются. Средний линейный
score повышается на0,033996. Проверенная аддитивная декомпозиция даёт, например,
+0,021996 от candidate_distinct_insertion_days и+0,007750 от hybrid entropy;
это механические score contributions, не causal quality effects. Небольшие числовые
изменения dense_margin и один stripped query тоже сохранены. Online дату нельзя
восстановить из gold/QA metadata ради возвращения старого распределения.

Новые кандидаты устраняют это различие **в своих training inputs**, обучаясь на
фактических service features. Исторический deployment не переписывается. Одновременно
изменены training targets и calibration, поэтому причинный эффект только одной
правки не выделен. [Audit export](../experiments/results/nc18_router_contract_v1.json).

## Качество и ошибки выбора

На score408 mean nDCG10 fast0,301436, global0,319931. Global улучшает118запросов,
ухудшает77, оставляет213без изменения. Outcome-aware выбор лучшего fast/deep на каждом
вопросе даёт0,345871; это недоступная online верхняя оценка для этих двух действий.

| Метод | Deep queries | Mean CE-pair proxy | nDCG10 | Random expectation при том же числе |
|---|---:|---:|---:|---:|
|Frozen deployed|266|65,20|0,310866|0,313494|
|Gain/full nominal25%|98|24,02|0,307055|0,305879|
|Gain/full nominal50%, primary|227|55,64|0,309650|0,311726|
|Gain/full nominal75%|315|77,21|0,314598|0,315716|
|Gain/no-explicit-time nominal50%|208|50,98|0,310580|0,310865|
|Risk/full nominal50%|219|53,68|0,311518|0,311364|
|Density exact227calls|227|55,64|0,309367|0,311726|

Реальный CE count нового collection40900 не равен selective policy cost из этой
таблицы: таблица рассчитывается offline по замороженным действиям. Time proxy не
подменяет ms; новые кандидаты не имеют live HTTP measurement.

Primary family3, paired group bootstrap4000/1729, Bonferroni98,3333%:

| Сравнение | ΔnDCG10 | Скорректированный интервал |
|---|---:|---|
|Gain50−same-count random expectation|−0,002076|[−0,009890;+0,005620]|
|Gain50−density exact count|+0,000283|[−0,011062;+0,011705]|
|Deployed−same-count random expectation|−0,002628|[−0,010579;+0,004835]|

Все интервалы включают0. Primary candidate не удовлетворяет заранее заданному
условию двух положительных нижних границ. Остальные варианты описательные;
выбор нового «победителя» среди них не выполняется.

Frozen deployed пропускает47из118positive случаев и выбирает54из77negative;
ещё141из266выбранных запросов имеет нулевой quality delta. Gain50 пропускает54positive
и выбирает39negative. Нулевое изменение nDCG не доказывает отсутствия любой пользы
для пользователя или истинную нерелевантность документов — это итог данной метрики.
Descriptive benefit AUC: deployed0,4562, matched gain0,4892, no-explicit-time0,5149,
risk0,4905. Для AUC отдельный significance test не заявляется. Calibration bins
не показывают монотонного роста observed gain; они не становятся новым правилом.

![Качество, бюджет и первичные интервалы NC18](thesis/figures/nc18_router.png)

## Что проверено по времени

Повторно воспроизведены900NC14 и1200NC13сохранённых HTTP traces, source/plan hashes
и метрики; никакой новый GPU/HTTP workload для этих цифр не запускался. NC14:
adaptive/shuffled5800pairs на блок, global10000; mean100request wall25,2073/25,2417/
33,9533с. Наблюдаемое adaptive сокращение wall time25,76% относительно global.
Три повторения одного validation100/99groups не дают300quality samples.

Сохранение качества, production SLO, request peak VRAM и преимущество при равных
миллисекундах этим не доказаны. Первичные superiority интервалы и old NI статус
не заменяются удачными описательными средними. Доступ к старому validation gold
при проверке исторического HTTP результата изолирован от нового router training;
он не использовался для fit/thresholds/candidate selection.
[Read-only cost replay](../experiments/results/nc18_router_cost_replay_v1.json).

## Решение и оставшиеся условия

Текущий цикл проверки выбранного семейства закончен: нет основания внедрять новый
candidate или объявлять решённой положительную гипотезу адаптации. Поддержаны
воспроизводимые результаты о границах метода, ошибках и contract drift. Это не
доказательство невозможности полезного роутера с другими признаками/данными.

NI — отдельная будущая цель, если нужен конкретный практический deployment:
надо определить сценарий, независимо обосновать acceptable quality loss и precision
для целевой популяции, затем зафиксировать один новый запуск. Нельзя выбрать margin
по проходящему CI или перенести Company variance на Ko-StrategyQA без проверки.
Резерв2216queries/1370groups сохранён. Другие models/seeds/sweeps автоматически
не запускаются, исследовательский вопрос на новый не подменяется.

## Воспроизведение

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/verify_nc18_router.py --verify
.venv/bin/python experiments/run_nc18_router.py verify
.venv/bin/python experiments/audit_nc18_router_contract.py --verify
.venv/bin/python experiments/verify_nc18_router_cost.py --verify
.venv/bin/pytest -q tests/test_nc18_router.py
```

Полный verifier повторяет training-only fit/OOFthresholds, frozen decisions,
density exact-count comparator, canonical group disjointness, source/gold/rank
и aggregate replay. Нужны сохранённые ignored raw/weights/traces. Recollection требует
чистого recorded source и нового output root; существующий collector отказывается
переписывать результаты. [Результаты](../experiments/results/nc18_router_v1.json),
[verification manifest](../experiments/results/nc18_router_verification_v1.json).

## Диплом и финальные проверки

Результат включён в раздел 6.23, таблицу 6.36, рисунок 6.11, FAQ и материалы доклада.
Обновлённые DOCX/HTML и 17 слайдов PPTX/HTML находятся в `artifacts/thesis_nc18_v2`.
Первая сборка v1 сохранена; v2 добавляет пропущенную подпись рисунка, обнаруженную
структурным тестом. Научные результаты и frozen experiment files не менялись.
Source/output/Office replay проходит: 2123 DOCX paragraphs, 48 tables, 11 media files,
17 slides. Все четыре Pandoc stderr logs пусты. [Build manifest](../experiments/results/nc18_thesis_build_v2.json).
Сверка текста: 65 sections, 47 captioned tables, 11 figures, 0 problems;
все 79 ранее зарегистрированных числовых утверждений проходят. Новые NC18 значения
проверяются отдельным source/training/freeze/gold replay.

Полный CPU suite: **740 passed, 6 optional skips, 1 существующее SQLAlchemy warning**.
`ruff check .` и `ruff format --check .` проходят для 568 Python files.
Отдельный полный NC18 verifier проходит, GPU свободен, фоновых очередей нет.
API/UI и зависимости не менялись, web/build заново не запускались.
Оценка доклада по 982 словам — 7,55–8,93 мин при 110–130 слов/мин, не живая репетиция.
Вузовский template, PDF, финальная пагинация и офисная visual review по-прежнему
не подтверждены. Raw, weights, vectors, logits, fitted candidate JSON и Office exports
остаются ignored; в Git только код, небольшие manifests/aggregates и материалы текста.
