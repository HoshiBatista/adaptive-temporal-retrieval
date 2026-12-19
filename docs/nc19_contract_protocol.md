# NC19 — факторная проверка обучающего контракта роутера

Только ранее наблюдавшиеся Company train: те же409router-fit и408score queries,
без model-fit group overlap. Новая нейронная оценка не нужна; используются NC18/NC17
проверенные embeddings, ranks и matched-service targets. Query.strip одинаков везде.

Четыре train feature cells: known100,unknown100,known300,unknown300. Timestamp known
читается только для409training IDs и не передаётся при score inference: score всегда
реальный unknown/top300. Gold/CE никогда не являются routing features. Пары raw
features пересчитываются на одинаковых cached rankings; unknown300 должен точно
совпасть с сохранёнными service features. Тексты и исходные qrels не меняются.

Во всех cells одинаковы target global-fast, Ridge(alpha1), imputation/scaling,
пять train group folds1729 и OOFquantile threshold nominal50%. Нет HPO. Все decisions
сохраняются до нового чтения score gold, историческая exposure раскрывается.

Primary family3: средний unknown-known effect, средний depth300-depth100 effect,
их difference-in-differences interaction. Парный group bootstrap4000/1729,
Bonferroni98,3333%CI. Раскрываются все четыре качества/числа deep calls. Эффекты
касаются зафиксированной training procedure и данного development split; это
не доказательство общей причинности или полезности knowledge validity timestamps.
Бюджет — training threshold, не hard cap; разные realised rates тоже результат
проверяемой процедуры, а не утверждение равной стоимости. Нет NI/новой policy adoption.
