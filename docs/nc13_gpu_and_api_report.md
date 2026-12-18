# NC13: реальные GPU/HTTP измерения

Frozen N1-inner0 deployment, исходная Company-only409query Ridge policy без refit.
100ранее наблюдавшихся validation queries /99groups; шесть методов × concurrency1/2.
Всего1200HTTP requests:100запросов ×6методов ×2уровня concurrency; c1only для качества.
Startup 40.46s отдельно, corpus-vector cache уже создан smoke.

| Метод | nDCG10 | Mean CE pairs | p50 c1 ms | p95 c1 ms | p50 c2 ms | p95 c2 ms |
|---|---:|---:|---:|---:|---:|---:|
|fast|0.353771|0.00|130.81|176.71|257.59|311.11|
|global_fused|0.379992|100.00|344.92|492.84|694.54|871.73|
|var_ce|0.346073|17.35|151.40|199.63|309.73|369.04|
|adaptive|0.374059|58.00|259.70|431.81|514.39|788.13|
|margin_rule|0.348569|27.00|137.87|431.97|291.07|733.99|
|random_route|0.366112|26.00|131.62|384.23|290.69|634.71|

Primary adaptive-minus-same-rate-random: delta 0.005080,
95%paired group CI [-0.007241810331270716, 0.017787646141422187],2000draws/1729. Интервал включает0;
преимущество не установлено. Это не доказательство эквивалентности.
Adaptive использует58пар в среднем против100у global, но near-equality качества
и non-inferiority отдельно не проверялись. Live random имеет долю.26, adaptive.58;
same-rate random comparator вычислен offline и не доказывает равные миллисекунды.

![Observed quality/latency](thesis/figures/nc13_live_quality_latency.png)

## Проверка и границы

CPU replay проверил1200трасс, hashes, nDCG/Recall по исходным опубликованным gold IDs,
принадлежность validation и полное повторение группового анализа. Relevant core,
helpers/configs совпадают с recorded commit090246c. Working-tree dirty flag был true
и сохранён: параллельно готовился независимый data audit; чистый checkout не заявляется.
Во время замера выполнялась небольшая CPU/network metadata-аудитная работа, без
другой GPU-задачи. Фиксированный порядок методов, warm loopback, закрытая нагрузка
и один inference lock ограничивают вывод: это development measurement, не production SLO.
Request peak VRAM не измерен: profiles_at_ready отражают startup, а не весь workload.
Статические N1 числа не объединяются с историческим full R2b/R3 leaderboard.

## Короткий GPU-профиль

Выбраны64самых длинных текста блока HSM73728:77824, без relevance labels.
Каждый batch в отдельном CUDA процессе, FP32/eager/TF32off, eval/inference mode.
| Batch | Peak allocated GiB | Forward for128docs s | Cache bitwise equal |
|---|---:|---:|---|
|16|0.881|0.678|True|
|32|1.315|0.691|True|
|64|2.182|0.718|True|

В этой короткой пробе замедление не воспроизведено. Последующий полный4096document
[allocator pilot](nc13_allocator_report_ru.md) воспроизвёл проблему и проверил
resource-only cache release с bitwise parity. Короткие64документа были недостаточны
для вывода об устойчивой работе; уникальная причина драйвера не установлена.

[Protocol](nc13_protocol.md), [API export](../experiments/results/nc13_api_v1.json),
[CPU verification](../experiments/results/nc13_api_verification_v1.json),
[GPU pilot](../experiments/results/nc13_gpu_profile_v1.json).
Rebuild: `uv run --frozen python experiments/report_nc13_runtime.py`.
