# NC13: устойчивое управление CUDA-кешем

Короткая проверка64документов не воспроизводила задержку. На полном блоке4096HSM
получено контролируемое различие двух режимов с одинаковыми batch64,512tokens,
FP32/eager/TF32off, eval/inference и pretrained E5. Relevance labels не использовались.

| Режим | Завершено батчей | Время | Память |
|---|---:|---|---|
|Native|34/64|Остановлен по90second cap|Максимальный резерв между батчами17548967936bytes|
|Release unused cache per batch|64/64|23.232s|Peak reserved 2485125120bytes; peak allocated 2410193920bytes|

Для всех4096векторов release-режим побитово совпадает с исходным cached batch64;
max absolute error0.0. Между батчами его reserved memory505413632bytes. Это проверка
сохранности численного результата на одном блоке, не универсальная теорема.

Первый инструментированный NC13 continuation остановлен для диагностики; его roots
и логи сохранены. Факт KeyboardInterrupt в статусе не означает отмену пользователем.
В новом root меняется только жизненный цикл неиспользуемого CUDA-кеша E5. Выбор weights,
precision, tokenization, batch64, pools и router неизменен. Причина конкретного поведения
драйвера/allocator за пределами этого контроля не установлена. Порядок режимов фиксирован;
это runtime diagnosis, не новая retrieval-новизна и не production throughput benchmark.

[Protocol](nc13_allocator_protocol.md), [measured export](../experiments/results/nc13_allocator_profile_v1.json),
[interrupted attempt](../experiments/results/nc13_interrupted_attempt_v1.json),
[resource-only continuation](nc13_safe_continuation_protocol.md).
