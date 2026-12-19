# NC17 — пилот вариативности качества выбранной политики

Проверены408official Company train queries/399groups,исключённые из1241E5/CE fit
и409router-fit IDs. Использованы те же frozen N1 weights/policy,что в HTTP NC13/14;
обучение и подбор threshold не выполнялись. Gold не загружался в SearchEngine,
маршрут выбирался до CE. Совместный запрос fast/global/adaptive разделяет100CE
pairs; это измерение качества и вариативности, **не** сравнение latency методов.
Исторический BM25 cache математически восстанавливает top300; corpus vectors и
исходные document insertion metadata проверены. Цели нативной временной оценки нет.

## Сохранённый первый запуск

Первый raw-input run выполнил40800CE pairs за113,68с. Adaptive выбрал deep266раз;
средние nDCG10 fast0,301436/global0,319931/adaptive0,310866. Разностьadaptive−global
−0,009065,exploratory95%group CI[−0,016986;−0,001201]. Это development,не NI.
Source a9a7e5d,все traces/source/feature/route/logit/gold replay проходят.

После запуска обнаружена пропущенная нормализация HTTP-ввода: у query974 внешние
пробелы,а SearchRequest удаляет их. Для этого запроса E5 token IDs различаются;
Kiwi и100CE pair token IDs совпадают,но этого недостаточно для гарантии того же
candidate pool. Результат и protocol v1 сохранены неизменными. Отдельный v2
пересобирает все408запросов с query.strip; итоговый planning будет опираться на него.
Это исправление входного контракта,не отбор лучшего исхода. Diagnostic:
[canonicalization](../experiments/results/nc17_input_canonicalization_v1.json).

Первоначальная sensitivity при предположении zero true loss давала6449/1613/404/101
groups для допусков.0025/.005/.01/.02. Если предположить истинную разность равной
наблюдавшейся raw mean,первые два допуска недостижимы увеличениемN,а оставшиеся
оценки46102/338. Это sensitivity assumptions,не гарантированная мощность и не
обоснование выбора удобного margin. Company variance может не переноситься на
зарезервированный Ko-StrategyQA домен. Пользователь требований пока не сообщил;
selected margin остаётсяnull,confirmatory test не выполняется.

## Воспроизведение

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc17_precision.py --verify
```

CPU replay проверяет исходный lexical/dense→fast,19pre-CE features,policy decision,
call counters доCE,logits→fusion→published train gold и399-group planning formula.
Raw baseline:[aggregate](../experiments/results/nc17_precision_v1.json).
Исправленный HTTP v2 имеет отдельные roots/plan/export; v1 не переписывается.
