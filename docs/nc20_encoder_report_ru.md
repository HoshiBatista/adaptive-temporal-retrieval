# NC20 — отдельные optimization и mining perturbations

Все пять CUDA trajectories завершены: fixed1241fit/409score queries,399score groups,128updates ×32examples. Query-positive support и batch order неизменны; epoch selection/HPO нет. Это короткий development pilot,не full FC replication.

| Job | Hybrid nDCG10 | Dense nDCG10 | Training s |
|---|---:|---:|---:|
|reference|0.309585|0.279823|247.26|
|optimizer1730|0.310389|0.279035|247.91|
|optimizer1731|0.310452|0.286018|248.42|
|mining1730|0.309997|0.287185|240.47|
|mining1731|0.311732|0.275118|244.33|

## Primary family4

| Contrast vs reference | Δhybrid nDCG10 | 98,75%group interval |
|---|---:|---|
|mining1730_minus_reference|+0.000413|[-0.007822;+0.008344]|
|mining1731_minus_reference|+0.002148|[-0.004763;+0.008717]|
|optimizer1730_minus_reference|+0.000804|[-0.005448;+0.007277]|
|optimizer1731_minus_reference|+0.000868|[-0.005813;+0.007524]|

Все четыре скорректированных интервала включают0. Эквивалентность не установлена. Нельзя приписать большой прежний разброс только optimization seed или только mining: здесь дополнительно фиксированы бюджет,данные и отказ от epoch selection. Перенос результатов128updates на full training не доказан.

Descriptive sample SD hybrid: optimization0,000484,mining0,001140. Эти три точки в каждой группе имеют общий reference и одинаковые score queries; это не генеральная оценка variance и не1227независимых вопросов. Mining меняет тексты/паддинг/dropout consumption даже при фиксированном optimizer seed.

Base checkpoint сообщает unexpected position_ids buffer; gradient checkpointing отключает use_cache. Логи сохранены,official-source numeric parity не заявляется. В процессе параллельно выполнялись небольшие CPU-тесты и сетевой аудит источников; только один GPU model был активен. Training/job seconds не являются изолированным latency benchmark.

Исходный student каждый раз начинает с pinned base. Seeds1729/1730/1731 не выбирают нового победителя для переноса: reference остаётся1729. Score corpus30000/RRF60/top300 и published qrels одинаковы. Test447/validation/reserved2216 не оцениваются.

Полный CPU replay проверил source/config/checkpoint,training support/negative/batch hashes,corpus/query embeddings→dense/RRF ranks,original train-score gold,paired group intervals. Все пять trajectories должны завершиться до нового score access.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/analyze_nc20_encoder.py 20 --verify
```

[Протокол](nc20_encoder_protocol.md), [results](../experiments/results/nc20_encoder_v1.json).

Следующий NC21 использует исправленную до fit версию2common support: 38queries/92positive-examples исключены из обеих arms из-за unequal unique-negative count. Нейронные outcomes для такого отбора не использовались; старые arrays/configs сохранены.
