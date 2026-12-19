# NC26 — выбор25кандидатов внутри фиксированного head100

Продолжение H3 на тех же409fit/408score группах, исторический Company development.
Используются только сохранённые fast ranks, pre-CE corpus/query embeddings и тексты.
Все25выбранных документов оцениваются CE и переставляются только между своими
исходными позициями. Остальные позиции сохраняются одинаково во всех вариантах.
Fusion alpha.25 и стандартирование считаются только по выбранным документам.
При выборе top25 процедура обязана совпасть с selective_fusion(k25).

Сравниваются top25, random25(seed1729), uncertainty25, near_duplicate25 и learned25.
Near_duplicate выбирает документы с максимальной cosine близостью к другому
документу head100. Это фиксированный25парный контроль близости, а не оригинальный
VAR-CE с переменным размером семей. Uncertainty сортирует по абсолютному расхождению
sparse/dense рангов, нормированному на300. Все ties по document ID.

Learned25 — Ridge(alpha1) с train-only imputation/scaling. Шесть признаков документа
считаются до CE — fast rank/100, sparse rank/300, dense rank/300, cosine с запросом,
максимальная cosine с другим head100 и log(1+длина текста). Training target равен
разности вклада документа в DCG@10 между full CE fusion и fast, нормированной
на query IDCG. Target использует training qrels и full CE ranks только offline.
Он является proxy индивидуальной пользы при взаимодействии документов.

Две основные разности learned25−top25 и learned25−random25. Family2,97,5%paired
group bootstrap4000/1729, fixed predictions. Uncertainty/near_duplicate описательные.
Все masks фиксируются до нового score-gold анализа, победитель не выбирается по score.
Практический margin не задан. Ни novelty, ни native validity, ни latency по proxy
не заявляются. Неизвестная релевантность не доказывает нерелевантность.

Source/config/hash/group проверки наследуются от NC24. Raw/text/embeddings и
выбранные IDs остаются ignored. Полный replay повторяет features,training,selection,
source ranks/qrels и CIs. Новые GPU/model-fit данные для cached этапа не нужны.
