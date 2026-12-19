# NC22 — фиксированный base-anchor pilot

Один lambda1anchor job завершён:128updates,тот же reference1729support/mining/batches,query128/passage train256,последнее состояние. Teacher — pinned base query/pass embeddings на fit queries/corpus,без score labels. Второй GPU model одновременно не загружался.

Внешний GPU collection двух checkpoints на том же Ko-StrategyQA KOdev592queries/375groups/9251docs завершён за47,22с. Это уже наблюдавшийся development,не fresh independent confirmation. Native validity и TEMPO transfer не измеряются. Резерв2216queries не открывался.

| Domain | Reference nDCG10 | Anchored nDCG10 | Δanchor−reference | 97,5%group interval |
|---|---:|---:|---:|---|
|Company409|0.309585|0.305814|-0.003770|[-0.008979;+0.000958]|
|KOdev592|0.680420|0.684956|+0.004536|[+0.000947;+0.008289]|

Prespecified family2/2000group draws/1729. На KOdev установлен положительный контраст против unregularized short-budget reference. На Company среднее ниже,CI включает0:сохранение качества,эквивалентность и NI не установлены. Lambda не подбиралась по внешним scores,победитель среди seed variants не выбирался.

Контекст:исторический zero-shot KOhybrid NC17 равен0,687517. Текущий anchored0,684956 не доказывает превосходства над zero-shot или полного устранения negative transfer;новый zero-shot contrast не был primary и не объявляется подтверждающим тестом. Перенос результата на TEMPO,другие seeds или полный training budget не измерен.

Фиксированная добавка — половина mean cosine drift query/pass representations к base eval-vectors. Teacher passage truncation256совпадает со student training;query128тот же prefix/normalization. Оба студента начинают с того же base и используют одинаковые data/batch/optimizer settings. Отличается только fixed anchor objective;результат условен на этом seed и бюджете.

Внешние ranks сохранены до gold. CPU replay проверяет исходники/weights,corpus/query embedding hashes и полное dense/RRF восстановление,исходные qrels,375group mapping и два CI. Company ranks/score409replayed тем же verifier,что NC20. Никакой новый endpoint/service policy не внедрён.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/collect_nc22_external.py verify
```

[Общий протокол](nc20_encoder_protocol.md), [results](../experiments/results/nc22_encoder_v1.json).

Следующий завершающий шаг — source availability audit и доступный pinned TimelyRAG native auto control;это не репликация недоступных Q-TIE/TempRetriever целиком.
