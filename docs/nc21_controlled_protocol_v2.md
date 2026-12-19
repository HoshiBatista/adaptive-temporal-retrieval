# NC21 v2 — одинаковое число уникальных негативов до обучения

Дополнительный pre-fit audit выявил92paired positive-examples в исходном matching
с разным числом уникальных normalized negative texts: два source slots иногда
содержат exact aliases,matched-other slots различны. Слотов7везде,но effective
negative count неодинаков. Ни один NC21model ещё не обучался; score outcomes не
использованы для фильтра. Исходные caches/plans сохраняются без изменений.

До fit целиком исключить queries с таким несоответствием из обеих arms. Сохранить
все остальные правила NC20–22 protocol: одинаковый query-positive support,общие5
negatives,одинаковые128updates/seed/batches/teacher,base-cosine≤.02/length[.5,2],
minimum200training groups,primary family2hybrid+dense/97,5%group intervals.
Критерий исправляет наблюдаемый structural confound,не выбирает хорошие исходы.

Версия2имеет собственные ROOT/PLAN,recorded derived schedule hashes и teacher-array
hardlinks с проверяемой lineage к неизменному base cache. Это повторное использование
teacher,не независимая подготовка данных. В source/non-record оставшихся paired
rows одинаковое число уникальных negative texts. Не измеряются все возможные
составляющие сложности,а in-batch columns меняются вместе с intervention.
Record relation остаётся proxy,не native temporal applicability.

Исходные NN21 v1jobs не запускаются; версии не выбираются по score. Остальные
NC20/NC22jobs и их исходные configs не меняются. Никаких новых labels/NI/service adoption.
