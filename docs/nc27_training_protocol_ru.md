# NC27 — происхождение негативов на трёх проходах общей поддержки

Продолжение H4 после NC21v2. Общая поддержка1028queries/997groups/2568query-positive
examples, те же matched_source/matched_other schedules, проверенные до нового fit.
Все студенты стартуют с pinned base E5.241updates×32=7712presentations, примерно
три прохода7704examples плюс8циклических повторов. Это бюджет трёх проходов данной
поддержки, отличие от прежнего FC по составу/recipe сохраняется.

Основные6jobs — matched_source/matched_other при optimizer seeds1729/1730/1731,
неизменные mining support и batch order2729. Negative width7, unique-normalized
negative counts одинаковы в паре на каждом example. Fixed lr2e-5,weight_decay.01,
linear warmup25/241,temperature.05,query128/passage train256/eval512,FP32/TF32off.
Одно GPU job за раз,последний checkpoint,без HPO/выбора эпох/seed победителя.

Дополнительные4jobs с optimizer1729 — random,BM25 hard,dense hard,mixed negatives.
Они используют ту же поддержку и unique-negative counts по каждому примеру.
Пулы исключают все judged-positive normalized texts. Семь slots заполняются
повтором первого negative при необходимости сохранить source unique count.
Это descriptive controls, трудность и распределение повторов полностью не совпадают.
Dense mining использует pinned base corpus512/fitquery128 vectors, без score labels.
Mixed чередует BM25/dense и дополняется случайными при необходимости.

Оценка на тех же409Company score queries399groups, ранее наблюдавшийся development.
Основные2контраста — средний по трём seeds source−other для dense и hybrid nDCG10.
Family2,97,5%paired group bootstrap4000/1729. Усредняются query outcomes трёх
фиксированных training realizations. Интервал условен на них и не оценивает
генеральную дисперсию обучения. Индивидуальные seeds и Recall100 описательные.
Dense finding не переносится автоматически на hybrid/native temporal validity.

До fitting проверяются support/mining/batches и old input hashes, фиксируются
source/config/protocol. Ранги сохраняются до нового score-gold анализа. Веса,
teacher arrays и raw данные ignored. Резерв/validation/test не используются.
Новые results принимаются после source/checkpoint/array→rank/gold/group replay.
Старые128update NC20/NC21 артефакты и источники сохраняются.
