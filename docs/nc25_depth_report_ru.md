# NC25 — адаптивная глубина, качество и стоимость стадии CE

На409fit/408score queries399groups, ранее наблюдавшемся Company official-train,
обучены четыре Ridge модели ожидаемого gain для10/25/50/100пар. Multiple-choice
knapsack выделяет ровно10200пар на408запросов. Binary0/100 и fixed25 имеют тот же
бюджет. Source/protocol64c7d0a, pre-gold allocations17475e3.

| Основной контраст | ΔnDCG10 | 97,5% group CI |
|---|---:|---|
|Adaptive − binary|+0,004669|[−0,001873; +0,011544]|
|Adaptive − fixed25|−0,003092|[−0,008725; +0,002689]|

Оба интервала включают0. Преимущество изученного adaptive allocation не установлено.
Это batch policy с предварительным вычислением predictions всех запросов. Bootstrap
условен на фиксированных обученных моделях и batch decisions. Практическая NI,
потоковое применение и преимущество над всеми возможными allocation methods
этим не установлены. Перенос или резерв не оценивались.

## GPU измерение

Один RTX5060Ti, один checkpoint, concurrency1, FP32/TF32off, два прохода408queries.
Порядок трёх policy циклический, во втором проходе обратный. Всего2448операций,
все2448ранжирований совпали с прежними traces. Max logit discrepancy5,25e-6.
Каждая policy обработала20400реальных CE-пар за два прохода.

| Policy | p50 стадии,мс | p95 стадии,мс | Суммарно за816операций,с |
|---|---:|---:|---:|
|Adaptive|29,56|215,17|42,77|
|Binary|0,0042|338,12|49,14|
|Fixed25|41,10|86,79|37,66|

Измерены tokenization/scoring/fusion и CUDA synchronization. Retrieval, routing и
knapsack заранее рассчитаны, поэтому это не full-request/HTTP latency. Binary p50
почти0объясняется75%запросов без CE. Равные пары не гарантируют одинаковое время.
Один эксперимент с повтором не устанавливает SLO или независимую временную
стабильность. Стадия fixed25 здесь суммарно дешевле adaptive.

Полный CPU replay качества и runtime traces проходит. Commands требуют локальные
ignored traces/weights/input hashes и не запускают новые GPU inference.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc25_depth.py verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/verify_nc25_runtime.py
```

[Quality protocol](nc25_depth_protocol_ru.md), [runtime protocol](nc25_runtime_protocol_ru.md),
[quality](../experiments/results/nc25_depth_v1.json),
[runtime](../experiments/results/nc25_runtime_v1.json).
