# Резерв новой выборки до просмотра парных transfer outcomes

Источник — тот же pinned Ko-StrategyQA conversion, его исходная часть `train`.
Она не использовалась для обучения наших Company моделей или router. Доступны2241
query ID;2orphan train qrel references без query text не восстанавливаются.
После коллекции dev ranks,но до расчёта и просмотра их quality metrics выделен резерв:
**2216unit queries/1370query groups**.25queries исключены из резерва, потому что
root/template-connected groups пересекаются с dev. Исходные данные/qrels не меняются.

Правило использует только publisher root IDs и нормализованный/number-masked текст
обоих языков. Подтверждённое отсутствие такого group overlap не равно полному
semantic/pretraining decontamination. Корпус общий9251, что допустимо для retrieval;
наличие corpus vectors не является inference на отложенных query IDs.

Публичный [ID manifest](../configs/experiments/nc17_reserved_cohort_v1.json) зафиксирован
локальным коммитом до чтения current model metrics; это не утверждение о remote
publication chronology. Metadata и50train schema records уже аудированы, поэтому
«новая» здесь означает отсутствие model outcome evaluations в нашем проекте,
а не полностью неоткрытый источник. Нейронные ранги/качество этих2216queries
**не вычисляются в текущей работе**; будущий запуск требует отдельного закрытия NI gate.

Пока нет практического допуска потери качества; пользователь подтвердил отсутствие
требований. Резерв не превращает старый Company precision pilot в гарантированную
мощность на другом домене. Структурные права/перевод и incomplete qrels ограничения
сохраняются. Резерв не является benchmark нативной временной применимости.
