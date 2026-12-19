# NC17 — независимый перенос при сохранённом языке

Зафиксированный до исходов опыт выполнен на всех592dev unit queries Ko-StrategyQA,
375исходных вопросах/группах и полных9251документах в каждом языке. Korean/English
версии имеют одинаковые IDs и qrels; Korean subset точно совпал с pinned MTEB data.
50train records и ограничения источника проверены в [data card](nc17_transfer_data_card_ru.md).
Ни одна наша модель или threshold не обучались на этом источнике. Source commitc77f09e.

## Результаты

| Язык и метод | nDCG@10 | Recall@100 |
|---|---:|---:|
|Korean BM25|0,585151|0,807927|
|Korean zero dense|0,751570|0,889587|
|Korean tuned dense|0,697008|0,860055|
|Korean zero hybrid|0,687517|0,903523|
|Korean tuned hybrid|0,679195|0,888320|
|English BM25|0,677403|0,875330|
|English zero dense|0,819962|0,917089|
|English tuned dense|0,785138|0,908305|
|English zero hybrid|0,770776|0,926267|
|English tuned hybrid|0,767199|0,923170|

| Primary family3,hybrid nDCG10 | Delta |98,3333%group CI|Gains/losses/ties|
|---|---:|---|---|
|Tuned−zero,Korean|−0,008322|[−0,017731;+0,001366]|86/109/397|
|Tuned−zero,English|−0,003577|[−0,010221;+0,003102]|61/68/463|
|Парная разность этих эффектов,KO−EN|−0,004745|[−0,015745;+0,006541]|118/126/348|

Group bootstrap2000/1729,семейство3сравнения. Ни один primary CI не исключает0:
преимущество tuning не установлено, подтверждённое ухудшение в этом семействе
также не объявляется. Разность dense means описательная, не новый выбранный
после исходов primary test. Более высокий mean zero dense не превращает его
в заранее проверенного победителя над всеми методами.

Сохранение корейского языка само по себе не дало установленного положительного
переноса в этом протоколе. При этом результат **не доказывает**, что язык не влияет:
interaction CI широк, меняются корпус/стиль и присутствуют артефакты DeepL.
Считать TEMPO-регрессию объяснённой только языком нельзя; эквивалентность эффектов
на языках не проверена. Полноценная причинная декомпозиция домена/языка не заявляется.

## Сопоставимость

Модели — pinned zero multilingual-e5-small и N1-inner0 tuned encoder`fcad…`.
Тексты title+text; query128/passages512,batch64,FP32/TF32off. В каждом языке один
Kiwi BM25 top300 и неизменный RRF60 с dense top300,выход100. Encoder и язык
обрабатывались последовательно, release unused CUDA cache каждый batch. Никакого
CE/router,подбора квот или выбора «удачных» вопросов. Все четыре arm ranks сохранены
до quality metrics. Кардинальность и qrels structure до inference уже аудированы.

Вся очередь122,91с,включая CPU lexical build,model loading и corpus encoding;
каждый encoder/language arm около20–21с. Максимум PyTorch allocated2,411GB,
reserved2,487GB. Это не полный сервис/HTTP latency и не официальный MTEB score:
наш hybrid recipe отличается от leaderboard evaluation. При загрузке base weights
Transformers сообщил unexpected `embeddings.position_ids` buffer; checkpoint SHA
сохранён, численный рецепт не переключался и отсутствие этой заметки не выдумывается.

Опыт новый для проекта, но не гарантированно очищен от benchmark pretraining.
Exact overlaps с Company train/corpus равны0; semantic overlap не исключён.
NomaDamas card декларирует Apache2.0,MTEB metadata —CC-BY4.0; исходные тексты
сохраняют свои права. Raw/evaluator не перераспределяются. Dataset — переведённый
Wikipedia evidence retrieval, не native document-validity или QA-generation test.

## Независимый резерв и воспроизведение

До вычисления этих исходов отдельным коммитомa4ad2ef закреплён резерв
2216source-train queries/1370groups,не пересекающийся с dev по root/templates.
25train queries исключены из резерва по пересечению групп; raw qrels не менялись.
Их model outcomes **не вычислялись**. При отсутствии практического NI margin
они не расходуются на новый тест. [Reservation](nc17_reserved_cohort_ru.md).

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc17_transfer.py --verify
.venv/bin/pytest -q tests/test_nc17_transfer.py
```

CPU replay проверяет frozen source/input hashes,четыре пары embeddings→dense ranks,
shared lexical→hybrid,original qrels→metrics и375-group primary intervals.
Модельные weights не загружаются на CPU/GPU при replay; проверяются их hashes.
Corpus/query vectors,rankings,source snapshots остаются ignored.
[Aggregate](../experiments/results/nc17_transfer_v1.json),
[protocol](nc17_transfer_protocol.md).
