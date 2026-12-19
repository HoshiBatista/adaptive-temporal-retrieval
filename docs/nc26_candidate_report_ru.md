# NC26 — фиксированный выбор25документов

Source/protocol ae0450b и решения до нового gold анализа3eae86b. Обучение409queries,
score408queries/399groups, прежний Company official-train. Все стратегии выбирают
ровно25из одного head100. Неоценённые документы сохраняют позиции. Чистые признаки
вычисляются по fast ranks, lexical/dense ranks, cosine и длине текста.

| Основной контраст | ΔnDCG10 | 97,5% group CI |
|---|---:|---|
|Learned − top25|−0,008699|[−0,015936; −0,001775]|
|Learned − random25|+0,002170|[−0,003562; +0,008410]|

Обучаемый выбор ухудшает качество относительно top25. Превосходство над random25
не установлено. H3 в этой реализации не поддержана. Training target представлял
индивидуальный вклад документа в изменение DCG полного пути. Это proxy, который
не учитывает все взаимодействия выбранных документов. Сравнение не исключает
пользу других целей, признаков или способов слияния.

Uncertainty и near-duplicate25 являются описательными контролями. Последний имеет
фиксированный бюджет25и отличается от оригинального VAR-CE. Нельзя объявлять
его полной репликацией VAR-CE. Новая policy не внедрена, runtime нового отбора
не измерялся. Этап cached, без нового neural inference и без обращения к резерву.

Тест проверяет сохранение неоценённых позиций, точную parity top25 с прежним
prefix fusion и запрет использования logits невыбранных кандидатов. Полный replay
повторяет features/training/selections/source qrels/ranks и group intervals.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc26_candidates.py verify
```

[Протокол](nc26_candidate_protocol_ru.md),
[результаты](../experiments/results/nc26_candidates_v1.json).
