# NC16 — одинаковый бюджет кандидатов и downstream GPU-проверка

Пункт3 завершён как train-only development experiment, без подбора квот по внешним
результатам. Использованы409N1-inner0score queries/399groups из Company train,
исключённых из1241model fit queries; проверены границы целых query groups. Эти
score outcomes наблюдались раньше, поэтому эксперимент не fresh confirmatory.
Validation495, test447 и external gold не открывались. Корпус общий30000passages;
projected reader не декодирует посторонние QA/gold при чтении общего корпуса.

## Контроль

RRF объединяет Kiwi top300 и tuned E5 top300, выдаёт100candidates. Новый balanced
pool сохраняет его top10 и поочерёдно добавляет уникальные sparse/dense candidates,
пока не получит100; хвост упорядочивается исходным RRF score/ID. Gold и CE scores
не участвуют в этом выборе. Новая policy заменяет в среднем8,3545документа.

Те же frozen N1 weights: encoder`fcad…`,CE`df6d…`; CUDA FP32,TF32off,seed1729.
Свежая64passage cache probe дала max abs error2,98e−8 при cap1e−5. Все409обычных
RRF head100 точно совпали с историческим N1 cache. Это parity быстрого пула,
не утверждение идентичности historical CE: здесь явно longest_first pair truncation.
Все pools записаны до gold, обе CE-перестановки завершены до чтения409train labels.

## Измеренные результаты

| Метод | nDCG@10 | Recall@100 |
|---|---:|---:|
|Sparse100, описательный контроль|0,176852|0,397922|
|Dense100, описательный контроль|0,308637|0,636186|
|RRF100|0,326459|0,609821|
|Balanced100|0,326459|0,595762|
|RRF100 + global fusion|0,339307|0,609821|
|Balanced100 + global fusion|0,340450|0,595762|

| Primary contrast, balanced−RRF | Delta |97,5%group CI|Gains/losses/ties|
|---|---:|---|---|
|Candidate Recall100|−0,014059|[−0,029590;+0,000003]|10/23/376|
|После global fusion, nDCG10|+0,001143|[−0,000942;+0,003607]|7/5/397|

Семейство2сравнения, Bonferroni, group bootstrap2000/1729. **Подтверждённого
улучшения ни по одному primary contrast нет.** Нижний Recall в среднем не следует
выдавать за подтверждённое ухудшение на выбранном скорректированном уровне:
верхняя граница+0,000002553. Нескорректированный95%интервал отрицателен, но не
заменяет primary family. Нулевой fast nDCG10 delta ожидается по конструкции top10.

Balanced спас4query без published positive и потерял последний positive у6;
добавлено11positive occurrences, удалено28. Qrels неполны: unjudged не считается
доказанно нерелевантным. Высокий descriptive Dense Recall100 не служит разрешением
после просмотра исходов выбрать новый primary comparator/победителя.

## Работа и ресурсы

Каждый arm оценил40900CE pairs независимо: всего81800. Порядок arms чередовался
между запросами; logits не переиспользовались для второго arm. Общий job187,16с
включает загрузку моделей, reuse corpus vectors и запись traces; это не cold
indexing throughput. Query encode0,177с, dense search/pool construction0,873с.
CE operation p50/p95 RRF0,20245/0,33738с, balanced0,20216/0,33284с; не HTTP latency.
CE phase peak allocated1,613GB/reserved3,217GB по PyTorch; E5 выгружен до CE.
Не заявляется production SLO или ускорение полного сервиса.

Вывод: простая равная квота источников здесь не дала установленного улучшения.
Рабочий retriever не изменён. Полезный результат — контролируемая проверка,
показывающая, что увеличение разнообразия источников само по себе не гарантирует
лучшего evidence pool. Внешний перенос этого intervention не запускался.

## Воспроизведение

Source commit3559b83, plan/source/model/cache hashes закреплены до inference.
Полные pools/components/logits хранятся ignored, агрегат не содержит benchmark text.
CPU replay проверяет input hashes, размер/состав pools,818trace coverage,
logits→fusion→original train gold→metrics и обе primary group CI.
Дополнительный source-tree verifier сверяет все tracked `src/temporalproof` bytes,
runner/helper/protocol/plan с исходным commit через `git archive`, проверяет CUDA
recipe и фактический pair budget. Git-история нужна; shallow clone должен включать
записанный source commit. Новых моделей/сетевых вызовов для replay нет.

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc16_candidates.py --verify
.venv/bin/python experiments/verify_nc16_evidence.py --verify
.venv/bin/pytest -q tests/test_nc16_candidates.py
```

[Результат](../experiments/results/nc16_candidates_v1.json),
[план](../configs/experiments/nc16_candidates_v1.json),
[протокол](nc16_candidate_protocol.md).
