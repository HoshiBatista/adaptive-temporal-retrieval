# NC14 — сколько данных нужно для проверки неухудшения

Пилот использует только134NC9 router-score запроса/133группы официального Company
train. Принадлежность проверена по исходному split manifest; Company validation/test
и TEMPO outcomes в расчёт не входят. Policy mean_full не переобучалась; CE фиксирован
как full-data seed1729/step388. Это ранее наблюдавшийся development, не новый тест.

Средняя разность policy-minus-full:−0,00175346;95%paired group interval
[−0,01499073;+0,01092729],2000draws/1729. Gains/regressions/ties:8/7/119.
Сам по себе этот интервал не доказывает non-inferiority или equivalence.
Cluster-influence SE=0,00663305; эффективное групповое SD для приближения=0,07649603.

| Sensitivity margin, absolute nDCG10 | Приблизительно независимых групп при истинной потере0 |
|---|---:|
|.0025|5789|
|.005|1448|
|.01|362|
|.02|91|

Использовано нормальное planning-приближение `(z_.95+z_.8)^2 * SD^2 / margin^2`.
Нулевая истинная потеря — оптимистичный сценарий; при отрицательной потере, близкой
к допуску, требуется больше данных. Переносимость оценённого SD на новый домен не
установлена. Таблица не является гарантированной мощностью и не служит выбором
«удобного» margin после просмотра исходов. Финальный NI-допуск не выбран, confirmatory
NI не запускался. Нужны независимое практическое обоснование допустимой потери и
сопоставимая нетронутая выборка.
NC9 pilot policy/CE отличаются от frozen N1 HTTP deployment; таблица показывает
масштаб неопределённости этой development-серии, а не обоснованный размер теста N1.

Повторные900HTTP requests на прежних100queries измерят вариацию стоимости, но не
дадут900независимых наблюдений качества. Подготовленный matched-budget workload
сравнит реальные adaptive и shuffled расходы при одинаковом числе CE calls, с
чередованием порядка методов. Он останется development-диагностикой; текущие Company
validation/test и уже просмотренные transfer данные не становятся confirmatory.

[Protocol](nc14_quality_latency_protocol.md),
[pilot export](../experiments/results/nc14_precision_pilot_v1.json),
[frozen HTTP plan](../configs/experiments/nc14_matched_http_v1.json).

При наличии сохранённых локальных NC9 inputs новый CPU-расчёт:
`uv run --frozen python experiments/plan_nc14_precision.py --evidence-repo <repo>`.
Скрипт не затирает существующий export; исходные hashes записаны в результате.
Первоначальный расчёт до правки только текстового warning сохранён отдельно в ignored
артефактах; числа не изменились, новая запись привязана к фактически исполненному коду.
