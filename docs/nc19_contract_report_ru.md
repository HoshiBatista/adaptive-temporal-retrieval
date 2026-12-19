# NC19 — отдельные эффекты обучающего контракта роутера

Факторный development study завершён. На четырёх обучающих вариантах фиксированы
matched-service targets, Ridge(alpha1), train groups, OOF calibration и один score
контракт unknown/top300. Дата score-запроса из QA не передаётся в inference.
409train /408score queries,399score groups, историческая экспозиция раскрыта.
Новых neural inference, обучения E5/CE или обращения к резерву нет.

| Train features | Число deep на408score queries |
|---|---:|
|known/top100|259|
|unknown/top100|142|
|known/top300|226|
|unknown/top300|227|

Все решения и model parameters зафиксированы до нового чтения score gold;
public freeze hash commit `b555e39`. Неисправный checksum абсолютного runner path
исправлен до какого-либо fitting, correction commit `8c63e96`; outcomes при этом
не рассчитывались. Protocol и исходный первый commit сохранены.

Primary family3, paired group bootstrap4000/1729, Bonferroni98,3333%CI:

| Effect | ΔnDCG10 | Interval |
|---|---:|---|
|unknown−known, средний по глубинам|−0,003136|[−0,008859;+0,002030]|
|top300−top100, средний по обработке даты|+0,002079|[−0,001849;+0,006310]|
|date×depth interaction|+0,004526|[−0,003453;+0,013897]|

Все интервалы включают0. Нельзя объяснить прежние потери качества исключительно
одним компонентом contract mismatch. Изменение доли deep calls установлено для этих
фактических решений; преимущество качества не установлено. Разные realised rates
не являются сравнением при одинаковых CE calls/ms; это эффект всей заданной training
procedure. Ни universal causality, ни equivalence, ни NI не заявляются.

Данные первичного механического аудита NC18 (184flips при прямой замене features
старой модели) не смешиваются с этим новым refit experiment. Здесь каждая модель
обучалась заново на своей cell с неизменными matched targets и calibration rule.
Политика сервиса не менялась. [Протокол](nc19_contract_protocol.md),
[результат](../experiments/results/nc19_contract_v1.json).

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc19_contract.py verify
```

CPU replay проверяет input hashes, переносимые параметры, frozen routes, ranks/gold,
три factorial contrasts и CI. Exact unknown/top300 feature parity проверена при freeze.
Следующий этап — отдельные perturbations optimization/mining с фиксированным support.
