# NC20–22 — фиксированные короткие encoder studies

Это ограниченные development pilots, не репликация full three-epoch FC и не новая
независимая оценка. Company model-fit1241/score409 groups фиксированы по N1inner0.
Не открывать Company validation/test и Ko-StrategyQA reserved2216 outcomes.

## Общий рецепт

Pinned original multilingual E5-small; один RTX5060Ti, FP32/eager/TF32off, grad checkpointing.
Во всех jobs ровно128optimizer updates,32query-positive примера на update,7explicit
negatives/пример плюс in-batch columns с тем же alias/positive masking. AdamW2e-5,
weight decay.01,13warmup updates из128,temperature.05. Query128/pass train256,
pass inference512,chunk16queries/32passages,pad32. Последнее состояние без epoch
selection/HPO; internal-dev не пересэмплируется. Один fixed mining draw на job,
не epoch-redraw. Cyclic stream одного фиксированного permutation(seed2729) покрывает
4096examples,не означает4096независимых запросов. Это бюджет пилота,не сходимость.

До neural fitting выполняется resource smoke3updates без quality scoring/selection.
OOM/нечисловая loss/timeout останавливают job, не запускают скрытый retry. Каждый
job имеет cap1800s. Source/config/hash проверяются; dirs не перезаписываются.
Сначала cache base passage embeddings256/512 и fit query embeddings128. Encoder
загружается один; anchor teacher хранится в arrays,не второй большой GPU model.
Fixed full Company corpus30000,Kiwi top300/RRF60, nDCG10/Recall100; ranks до gold.

## NC20: раздельные perturbations

Reference optimization1729/mining1729; optimization1730/1731 с теми же negatives
и batch schedule; mining1730/1731 с optimization1729 и тем же query-positive support.
Четыре primary contrasts каждого изменённого job против reference hybrid nDCG10;
Bonferroni98,75%group bootstrap2000/1729. Dense/Recall100,mean/SD/range secondary.
Три числа не дают генеральную variance estimate, reference общий. Mining меняет
тексты/паддинг и траекторию dropout consumption: это эффект mining procedure при
одинаковом seed,не полная ортогональная ANOVA двух независимых случайных процессов.

## NC21: matched negative origin

Для model-fit queries взять две фактические source-record negatives reference.
Найти non-record candidates из fixed lexical top300 с base512 cosine difference≤.02
и character-length ratio[.5,2],без replacement/positive aliases/record aliases.
Общие остальные5explicit negatives одинаковы в arms,без record aliases. В обеих
arms общий query-positive support/порядок/optimizer seed/128updates; один jobsource,
один jobmatched-other. Перед fit минимум200query groups,matching balance публикуется.
Primary family2: other-source hybrid и dense nDCG10,97,5%group intervals2000/1729.
Контроль только наблюдаемой base similarity и грубой длины,не всех трудностей;
in-batch pools меняются вместе с training intervention. Source-record — proxy,
не доказанная version chain или applicability gold; unjudged negatives не relabel.

## NC22: base-encoder anchor

Reference повторно используется без выбора seed. Один новый job с теми же support,
negatives,batches,optimization1729 и добавкой lambda1×mean cosine drift к base:
половина query и passage(256token)drift. Teacher vectors имеют те же prefix/truncation,
используются только fit queries и обычные corpus passages,без score labels/embeddings.
Никакого выбора lambda по TEMPO/KO. Сравнить anchored-reference Company409 и
Ko-StrategyQA KOdev592,семейство2/97,5%group CI. KO уже наблюдался в NC17: development,
не fresh external confirmation. Корпус9251/title+text,Kiwi/RRF/queries/qrels те же.
Переносимость на TEMPO и реальное время сервиса этими пилотами не устанавливаются.

Все configs фиксируются до новых quality outcomes. Не повышать steps/менять objective
после score для спасения гипотезы; любые дальнейшие предложения отдельно.
