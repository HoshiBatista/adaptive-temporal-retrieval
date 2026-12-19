# NC21 v2 — происхождение негативов при контроле наблюдаемой сложности

Оба CUDA jobs завершены и CPU-replayed. После pre-fit alias correction обучающий общий support1028queries/997groups/2568query-positive examples. Score409queries/399groups,все official Company train с исторической экспозицией.128updates,одинаковый optimizer seed и cyclic batch schedule.

Исходный matching имел92paired examples с разным unique-negative count. До обучения целиком исключены38queries из обеих arms,версия1не запускалась. Исходные caches/plans сохраняются. Новые arrays с hardlink lineage имеют отдельные root/config/protocolv2. Это structural filter,не отбор по модели или score gold.

Контролируются семь slots,число уникальных normalized negative texts в каждой паре и общие пять negatives. Для двух специальных slots:source-record против non-record,пары подобраны по pinned base512cosine и грубой длине. Source-record relation не доказывает native version validity.

Matching2056pairs:mean absolute cosine difference0,001655,max0,019874,character-length ratio[0,5;2]. Не контролируются все составляющие сложности;in-batch columns также меняются вместе с intervention. Unjudged negatives не объявлены истинно нерелевантными.

| Method | Source nDCG10 | Other nDCG10 | Other−source | 97,5%group interval |
|---|---:|---:|---:|---|
|hybrid|0.310435|0.308971|-0.001464|[-0.012403;+0.008664]|
|dense|0.280309|0.243083|-0.037227|[-0.053116;-0.022508]|

В заранее заданном семействе2dense ухудшается при замене source slots на matched non-record slots:интервал ниже0. У hybrid установленного различия нет. Это подтверждает вклад выбранной training procedure в dense retrieval при наблюдаемых matching controls,но не доказывает чистый временной механизм,универсальную пользу siblings или итоговый hybrid выигрыш.

Один seed,короткий fixed budget,одни score groups и неполные qrels ограничивают обобщение. Нельзя перенести dense contrast на hybrid или выбирать новую лучшую модель для внешней проверки. Ни service policy,ни native-valid-time gate не изменены.

CPU verifier проверяет committed source/config,teacher lineage,одинаковый support/mining/batches,checkpoints и embeddings→rankings→published gold→paired group CI. Семейство2/2000draws/1729; каждый интервал97,5%,не CI по всем прошлым исследованиям.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc21_controlled.py verify
```

[Протокол версии2](nc21_controlled_protocol_v2.md), [results](../experiments/results/nc21_encoder_v2.json).

Следующий этап использует первоначальный reference1729NC20 и один lambda1anchor job,не выбирает победителя из текущего эксперимента.
