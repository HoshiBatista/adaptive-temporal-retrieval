# NC18 — закрытие вопросов выбранного роутера

## Область и критерии

Это заранее фиксируемый development study на уже наблюдавшихся official Company
train query groups. Независимая confirmatory оценка и NI не заявляются. Пользователь
просит решить вопросы роутера; положительный исход не обещается. Вопросы:

1. Выполняется ли фактический pre-CE контракт без gold/CE inference features?
2. Сколько потенциального gain остаётся для selective routing и где ошибается policy?
3. Есть ли преимущество у фиксированных альтернатив, обученных на точном HTTP recipe,
   относительно простых same-call контролей? Причинный эффект одного изменения
   targets относительно старого обучения этим дизайном не изолируется.
4. Что измерено по стоимости и что остаётся условием подтверждения качества?

## Данные и фиксированный эксперимент

Нейронные E5/CE weights, fast/RRF/fusion, query128/passage512/pair384 longest_first,
FP32/TF32off, HTTP query.strip те же, что в NC17 HTTPv2 и frozen N1 service.
1241model-fit IDs исключены целыми группами. Для router fit берутся409inner0score
IDs, для development evaluation408outer-score IDs/399groups из NC17 HTTPv2;
они разделены целыми query groups. Их историческая экспозиция явно сохраняется.
Нет new model training; GPU собирает40900CE pairs для точного matched recipe.
Тексты/gold validation495/test447/transfer/reserved2216 не загружаются.

Shared NC17 collector сохраняет features/routes до CE, все ranks до gold; lexical
cache и corpus vectors проверяются по ранее установленным hashes. Collector progress
имеет историческое поле total408; фактический объём определяется409IDs и терминальным
счётчиком40900pairs, а не этим текстовым progress field. Исходный collector не меняется.

Ровно три заранее выбранных линейных варианта, без HPO: Ridge(alpha1) на gain,
та же модель без explicit temporal features, Ridge(alpha1) на gain+min(gain,0).
Median imputation/missing indicators/scaling обучаются только внутри training folds.
Пять deterministic group folds/seed1729 дают OOFscores для quantile thresholds при
nominal budgets.25/.5/.75. Финальные модели обучаются на409router-fit IDs; thresholds
не выбираются по score408. OOF используется для калибровки thresholds, отдельный
OOFquality result не заявляется. Порог0 также сохраняется как exploratory вариант.
Thresholds фиксируются на train, это не жёсткий онлайн cap, actual fractions сообщаются.

Все модели/scores/decisions записываются до загрузки score408gold. Frozen deployed
policy не меняется. Dense/CE results никогда не являются inference features;
portable JSON model inference принимает только точный pre-CE whitelist.

## Сравнения

Primary family3, Bonferroni98,3333%paired group bootstrap4000/1729:

- gain_full nominal50% минус random expectation при той же actual доле;
- gain_full nominal50% минус density comparator с тем же точным числом запросов;
- frozen deployed policy минус same-actual-count random expectation.

Density comparator использует только top10 near-duplicate density и ID tie-break
в фиксированном batch; это batch control, не новый streaming deployment. Random
expectation математически соответствует равномерному exact-count назначению,
но не является новым live HTTP workload или latency measurement. Ни CI вокруг0,
ни совпадение средних не означают эквивалентности. Primary gain candidate считается
поддержанным только при обеих нижних границах выше0; development scope остаётся.

Остальные budgets/variants/AUC/calibration bins и same-count outcome oracle —
descriptive/exploratory. Oracle использует score gold только offline и не включается
в router или дешёвые baselines. Сообщаются выбранные positive/negative/tie случаи,
пропущенный positive gain и вред от выбранного CE, постоянные/missing features.
Никакого выбора лучшего secondary варианта для нового теста после outcomes нет.

## Цена и правило остановки

Известные NC13/NC14 live HTTP traces/source/gold повторно проверяются, фактические
matched CE counts и counterbalanced wall times сохраняются. Новые candidate budgets
из этого анализа считаются только CE-pair proxy; старое время нельзя автоматически
приписать новой policy. Если новый candidate не поддержан, он не внедряется и новый
GPU sweep не ставится в очередь ради желаемого положительного результата.

NI margin остаётсяnull: практически допустимую потерю нельзя вывести из удобства CI.
Резерв2216queries/1370groups не расходуется. Целевой домен и justification margin/N
остаются условиями будущей проверки, а не результатами этого исследования.
Source/config фиксируются локальным commit до нового collection/fitting; remote
publication chronology не выводится только из Git timestamp.
