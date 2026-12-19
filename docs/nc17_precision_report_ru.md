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
пересобрал все408запросов с query.strip; итоговый planning опирается на него.
Это исправление входного контракта,не отбор лучшего исхода. Diagnostic:
[canonicalization](../experiments/results/nc17_input_canonicalization_v1.json).

## Итоговый запуск HTTP v2

Source aeee32c,408queries/399groups,40800CE pairs,114,43с,тот же FP32/TF32off recipe.
Все routes/features/logits/gold независимо повторно собраны. Средние качества,
число266deep queries и planning variance совпали с первым запуском; это измеренное
совпадение качества,а не предположение по похожим строкам. Для планирования
используется именно [исправленный export](../experiments/results/nc17_precision_http_v2.json).
Отдельные повторения не увеличивают независимую выборку: quality N остаётся408/399.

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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc17_precision_http.py --verify
```

CPU replay проверяет исходный lexical/dense→fast,19pre-CE features,policy decision,
call counters доCE,logits→fusion→published train gold и399-group planning formula.
Raw baseline:[aggregate](../experiments/results/nc17_precision_v1.json).
Исправленный HTTP v2 имеет отдельные roots/plan/export; v1 не переписывается.

## Готовность подтверждающей оценки

Теперь известны matching policy/weights pilot и конкретный group-disjoint резерв.
Но NI margin не обоснован,соответствующий размер выборки не выбран,перенос Company
variance на новый домен не доказан. Обновлённый [readiness](../experiments/results/nc17_confirmation_readiness_v2.json)
оставляет запуск заблокированным. Нельзя выбрать.02просто потому,что такой допуск
проходит наблюдавшийся интервал,или считать1370groups достаточными при нулевой
истинной потере,когда сам пилот допускает существенную потерю.
