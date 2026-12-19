# NC24 — первый контроль предсказуемости выигрыша

409 router-fit queries и408 score queries/399groups, group-disjoint с1241model-fit
и между собой, ранее наблюдавшийся Company official-train development. Использованы
готовые matched-service NC18/NC17 HTTPv2 traces, без новых нейросетевых расчётов.
Протокол/код зафиксированы bf787ab. Hash решений до нового анализа score gold
зафиксирован6160b9d. [Протокол](nc24_predictability_protocol_ru.md).

| Основной контраст | ΔnDCG@10 | 97,5% group CI |
|---|---:|---|
|Full Ridge − random expectation той же доли|−0,002176|[−0,009227; +0,004763]|
|Full Ridge − density того же числа|+0,001791|[−0,008787; +0,012121]|

204из408запросов направляются на глубокий путь,20400CE-пар как proxy. Это точный
batch budget. Стоимость в миллисекундах новой policy не измерялась. Mean nDCG10
full0,308508, density0,306717. Оба основных интервала включают0. Преимущество
изученного роутера не установлено. H1 об ограниченности сигнала остаётся открытой,
практический порог не задан. Нельзя заключить, что любой роутер невозможен.

Training OOF full benefit AUC0,564369, RMSE0,130405 — описательные показатели.
99моделей с перемешанными только training targets дали диапазон quantiles
2,5/50/97,5% для score mean0,306675/0,311051/0,316776. Full mean находится внутри
этого диапазона. Это отрицательный контроль, формальный p-value не рассчитывался.
Зависимость строк внутри групп не даёт интерпретировать его как точный
перестановочный тест. Secondary feature ablations не выбирались победителями.

Focused CPU test запрещает обращение к score labels во время decision freeze.
Полный replay повторяет input/group/hash проверки, fitting/OOF/permutations,
сохранённые решения, исходные qrels, основные контрасты и intervals.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc24_predictability.py verify
```

[Результаты](../experiments/results/nc24_predictability_v1.json),
[фиксация решений](../experiments/results/nc24_predictability_freeze_v1.json).
Устойчивость gain между seeds проверяется отдельно по историческим NC9 inputs
и не переносится автоматически на новый matched-service recipe.

Исторический NC9 replay успешно выполнен в изолированной копии исходного core
commit e628ab0 с текущим verifier и предоставленными локальными inputs. Прямая
проверка в текущем core сначала остановилась на source drift. После восстановления
исторических исходников проверены12checkpoints/4908query traces,12основных контрастов
и7router contrasts. Все три знака gain совпадают для88,02%из409queries, pairwise
agreement90,95–92,91%, средняя within-query SD0,012175. Это повтор старого измерения,
причины вариативности и новый matched-service рецепт им не изолируются.
[Manifest повторной проверки](../experiments/results/nc24_historical_seed_replay_v1.json).
