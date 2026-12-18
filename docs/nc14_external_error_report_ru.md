# NC14 — где теряется качество внешнего переноса

External terminal `finished`; только CPU-verified domains.
Описательный post-hoc разбор, без нового fit/выбора модели/значимости подгрупп.
Ниже gains/regressions относятся к tuned fusion против tuned hybrid на том же пуле.

| Domain | N | Pool misses | Head misses | Head ceiling | Fusion delta | Gain/loss/tie |
|---|---:|---:|---:|---:|---:|---|
|history|801|137|196|0.546654|-0.006811|[221, 210, 370]|
|hsm|150|20|25|0.697753|+0.001124|[43, 44, 63]|
|politics|150|9|22|0.709389|-0.039447|[35, 49, 66]|

![Candidate bottlenecks](thesis/figures/nc14_external_candidate_bottlenecks.png)

Отсутствие published positive в head100 ограничивает любую перестановку этого
head. Ideal-head ceiling — offline diagnostic с gold, не внедрённый алгоритм
и не routing feature. Неполные qrels не позволяют назвать unjudged нерелевантным.

| Domain | Top10 gained/lost | Recall100 delta max | Router delta | Gain/loss/tie |
|---|---|---:|---:|---|
|history|58/36|0.000000|-0.003199|[134, 125, 542]|
|hsm|8/5|0.000000|-0.003898|[30, 36, 84]|
|politics|4/7|0.000000|-0.018978|[22, 27, 101]|

Router-fast delta не является primary P3: P3 сравнивает с random expectation
той же доли CE. Его исходный скорректированный интервал сохраняется в NC13r.
Доменное среднее не подменяет pooled family и не доказывает причинный языковой
или временной механизм. Число CE в external — proxy, не новый live HTTP замер.

## Симметричные примеры

До5максимальных улучшений и до5ухудшений на домен, ties по query ID; только IDs/числа.

| Domain | Direction | Query ID | Fast nDCG10 | Fused nDCG10 | Delta |
|---|---|---|---:|---:|---:|
|history|best_examples|58627_668|0.301030|1.000000|+0.698970|
|history|best_examples|55753_796|0.218407|0.850345|+0.631937|
|history|best_examples|76215_116|0.000000|0.630930|+0.630930|
|history|best_examples|76250_114|0.000000|0.630930|+0.630930|
|history|best_examples|59371_616|0.000000|0.507896|+0.507896|
|history|worst_examples|72564_153|1.000000|0.000000|-1.000000|
|history|worst_examples|66169_496|1.000000|0.193426|-0.806574|
|history|worst_examples|63644_562|0.982892|0.242972|-0.739920|
|history|worst_examples|69824_327|0.921787|0.296082|-0.625705|
|history|worst_examples|69208_363|0.613147|0.000000|-0.613147|
|hsm|best_examples|14457_698|0.000000|0.630930|+0.630930|
|hsm|best_examples|2944_781|0.193426|0.613147|+0.419721|
|hsm|best_examples|13520_718|0.591235|1.000000|+0.408765|
|hsm|best_examples|3077_772|0.204382|0.613147|+0.408765|
|hsm|best_examples|14388_701|0.630930|1.000000|+0.369070|
|hsm|worst_examples|18672_660|1.000000|0.386853|-0.613147|
|hsm|worst_examples|17737_688|1.000000|0.570642|-0.429358|
|hsm|worst_examples|13038_734|0.558508|0.168128|-0.390380|
|hsm|worst_examples|17806_686|0.390380|0.000000|-0.390380|
|hsm|worst_examples|7343_744|0.613147|0.264068|-0.349079|
|politics|best_examples|87099_979|0.448644|0.877215|+0.428571|
|politics|best_examples|74084_1057|0.605260|1.000000|+0.394740|
|politics|best_examples|74803_1048|0.455605|0.817530|+0.361924|
|politics|best_examples|74997_1043|0.693426|1.000000|+0.306574|
|politics|best_examples|77681_1031|0.000000|0.296082|+0.296082|
|politics|worst_examples|91662_921|0.877215|0.184576|-0.692640|
|politics|worst_examples|75191_1040|0.613147|0.000000|-0.613147|
|politics|worst_examples|78147_1020|0.613147|0.000000|-0.613147|
|politics|worst_examples|74177_1055|0.919721|0.386853|-0.532868|
|politics|worst_examples|77317_1034|1.000000|0.500000|-0.500000|

Исходные docs/model/rank/gold hashes сверены до расчёта. Raw texts не публикуются.
Analysis export SHA256: `fe0acc1709061b932e6226b269f0b67db264461b2043b83978c46e10e413a119`.
[Protocol](nc14_external_error_protocol.md),
[export](../experiments/results/nc14_external_errors_v1.json).
Rebuild: `uv run --frozen python experiments/report_nc14_external_errors.py`.
