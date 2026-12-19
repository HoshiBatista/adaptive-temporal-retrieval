# Пункт4 — подтверждающий эксперимент качества и стоимости

Статус: **не готов к запуску**. Это завершённая подготовка условий, а не новый
confirmatory результат. Код readiness ничего не обучает и не открывает gold.

## Что фиксируем

Один primary quality contrast: frozen N1 Company-only adaptive Ridge против global
fusion100 из той же service pipeline; nDCG@10, статистическая единица — группа
запросов. До просмотра новых исходов определить practical допустимую потерю epsilon
и её независимое обоснование. NI требует нижнюю одностороннюю95%границу разности
выше−epsilon. Интервал, включающий0, сам по себе NI не устанавливает.

Успех должен одновременно включать качество и измеренную экономию времени на той
же нагрузке. Повторить counterbalanced порядок методов и matched-deep-count random
контроль NC14, фиксируя назначения до inference. Один GPU, cold startup отдельно,
warm requests при заданной concurrency; peakVRAM измерять именно во время requests.
Повторы workload не считаются дополнительными независимыми вопросами качества.

## Почему ещё нельзя запускать

1. Practical margin не задан и не должен выбираться так, чтобы пройти видимый CI.
2. Fresh cohort с подтверждёнными группами/отсутствием exposure не идентифицирован.
   Company validation/test и уже оценённые transfer/TEMPO не становятся свежими
   из-за нового имени эксперимента. Неиспользованные строки потенциального корпуса
   требуют protocol/overlap/label audit до inference, одного нового ID недостаточно.
3. NC14 train-only precision pilot использует NC9 mean_full и другой CE. Его
   planning variance нельзя автоматически перенести в N1 deployment. Нужен
   сопоставимый train-only pilot, затем обоснованный размер независимых групп.

Наличие JSON declarations не удостоверяет истинность freshness или пригодность
разметки. Readiness gate помогает не забыть условия; научная проверка provenance
и семантики остаётся отдельной необходимой работой. Никакого придуманного нового
датасета, меток или гарантированной мощности в план не добавлено.

```
.venv/bin/python experiments/check_nc16_confirmation.py --verify
```

[Specification](../configs/experiments/nc16_confirmation_gate_v1.json),
[readiness result](../experiments/results/nc16_confirmation_readiness_v1.json).
Дальнейшие входы: обоснование acceptable loss для практического сценария и
пригодная нетронутая query-group выборка; после них можно завершить power planning
и заморозить единственный подтверждающий запуск. Сейчас gold/inference не открываются.
