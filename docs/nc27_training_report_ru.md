# NC27 — три прохода и три зерна для контроля происхождения негативов

Все10GPU jobs завершены. Суммарное wall time jobs4197,98с, примерно70минут,
без финального CPU анализа. Каждый студент стартовал с pinned E5-small и выполнил
241update×32=7712presentations, примерно три прохода по2568examples плюс8повторов.
Общая поддержка1028queries/997groups. Company score409queries/399groups ранее
наблюдался. Резерв, validation и test в этой серии не оценивались.

## Основные результаты

| Source − matched other | Средний ΔnDCG10 | 97,5% group CI | Δ по seeds1729/1730/1731 |
|---|---:|---|---|
|Dense|+0,037415|[+0,025030; +0,050735]|+0,035374 / +0,044759 / +0,032113|
|Hybrid|+0,006904|[−0,002886; +0,016725]|+0,001837 / +0,011048 / +0,007827|

Для dense эффект поддержан при большем бюджете и всех трёх выбранных seeds.
Основной hybrid интервал включает0, поэтому соответствующее преимущество
не установлено. Family2,paired group bootstrap4000/1729. Усреднены query outcomes
трёх фиксированных optimizer seeds. CI условен на них и не оценивает генеральную
дисперсию обучения. Mining schedule и batch order фиксированы.

Источник negative — proxy общей записи. Matching контролирует base cosine,
длину, общую поддержку и число уникальных normalized negatives. Все возможные
различия трудности и temporal-validity mechanism этим не выделены. Отсутствие
qrel не доказывает нерелевантность кандидата. Старый FC отличается recipe и support.

## Все варианты

| Training variant | Dense nDCG10 | Hybrid nDCG10 |
|---|---:|---:|
|bm25|0.209442|0.299173|
|dense|0.178800|0.275670|
|matched_other1729|0.243425|0.317964|
|matched_other1730|0.239925|0.313148|
|matched_other1731|0.245909|0.316209|
|matched_source1729|0.278799|0.319800|
|matched_source1730|0.284684|0.324196|
|matched_source1731|0.278023|0.324036|
|mixed|0.206043|0.296193|
|random|0.324201|0.298659|

Дополнительные random/BM25/dense/mixed варианты имеют одно optimizer seed1729.
Они описательные, отдельные primary superiority comparisons не объявлялись.
Random dense0,324201 выше всех source dense means. Поэтому полезность source
в основной matched паре нельзя обобщать до превосходства над любым способом
подбора негативов. Для hybrid результаты отличаются. Победитель для нового
независимого теста по этой таблице не выбирался.

## Восстановление анализа и проверка

Все10jobs получили finished terminal и отдельные evidence commits. После них
первый analyzer остановился с KeyError score_group_of. В сохранённом плане группы
для fit и score находятся в group_of. Ошибка затронула агрегацию, обучение
и checkpoint artifacts завершились успешно.

Отдельный complete_nc27_analysis.py проверяет recorded group_of против
канонических train groups исходного split, отсутствие fit/score group overlap,
все опубликованные terminals, source/config/checkpoint/support/mining/batch hashes,
embedding→dense/RRF ranks, исходные qrels и заранее заданные CIs. Старый analyzer,
план, sources и checkpoints не изменялись. Recovery snapshot3d5765a содержит
выполненный расчёт. Текущий verifier дополнительно проверяет его исторический hash
и точно сравнивает все научные результаты. Изменения recovery после snapshot
касаются форматирования и проверки этого provenance, основной расчёт сохранён.

Контроллерский status.json с failed analysis остаётся историей сбоя. Итоговое
восстановление записывается отдельно в artifacts/nc27_control_v1/completion.json.
Не запускать обучение повторно по старому failed status.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/complete_nc27_analysis.py --verify
```

[Протокол](nc27_training_protocol_ru.md),
[результаты](../experiments/results/nc27_training_v1.json).
Следующим в согласованном плане остаётся NC28. Новая deployment policy и научный
приоритет по этим development результатам не объявляются.

Финальная проверка кода —752passed,6optional skips,один прежний SQLAlchemy warning.
Ruff lint иformat617files проходят. GPU свободен.
