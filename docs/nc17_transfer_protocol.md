# NC17, пункт2 — перенос с сохранением языка и парный языковой контроль

До новых model outcomes выбран один компактный опубликованный retrieval source:
Ko-StrategyQA (перевод StrategyQA через DeepL) и его опубликованные English pairs.
Это независимый от Company предметный корпус с evidence qrels; не benchmark дат
действия редакций и не замена основной retrieval задачи генерацией ответов.

Проверить availability/schema/rights/splits и50train examples до inference.
taeminlee conversion@7cececfcc209fc836e08d6ab7584cba776847cfa сохраняет9251corpus IDs
вko/en и2833queries; dev592/1145qrels заявлены MTEB snapshot
315b000dfa35ba4713d2a266d204e68f8ac80687. Эти числа ещё подлежат фактическому audit.
Первичный publisher NomaDamas@de5802f5200fdb48b93c9d900f9913a094bded88 декларирует
Apache2.0 в card; это не автоматическое разрешение на все исходные Wikipedia texts.
Raw/cards/evaluator source хранятся ignored, не перераспределять тексты/чужой код.
Проверить conversion dev qrels/corpus/query metadata по реальным MTEB parquet files,
а не доверять README. Официальный task/evaluation protocol прочитать, не исполнять
внешний код. Наша hybrid конфигурация не official leaderboard reproduction.

Один неизменяемый протокол: все dev queries с published positive, полный корпус
обоих языков, без выборки удачных IDs/удаления трудных passages. Модели — pinned
multilingual E5-small zero и frozen N1-inner0 tuned E5 (fcad),никакого fit.
Title+text с одним пробелом; E5 query128/passage512,FP32/TF32off,seed1729,batch64.
Каждый encoder и язык по одному на GPU; release unused cache каждый batch как
проверенная resource policy. Лексический Kiwi BM25 k1=1.5,b=.75,epsilon=.25 один
на язык,одинаков для zero/tuned; top300 каждого компонента,RRF60,выход100.
Dense-only и BM25 — описательные контроли. CE/router не добавляются в этот опыт.

Primary family3,group bootstrap2000/1729,98.3333%CI:
1. tuned-minus-zero hybrid nDCG10 наko;
2. та же разность наen;
3. paired interaction (tuned−zero)_ko − (tuned−zero)_en на тех жеquery/doc IDs.
Recall10/100 и dense arms описательные. Не объединять Company/TEMPO/Ko-Strategy
как одну primary population. При дублирующихся нормализованных/number-masked
query texts в любом языке соединять query IDs в одну bootstrap group без gold.
Также соединять все unit-query IDs одного исходного question ID: suffix `_N`
подтверждается publisher dev dictionary; иначе несколько разметок одного вопроса
ошибочно увеличат независимый sample size. Это решение принято до model outcomes.
Проверить exact query/corpus overlap с Company train; semantic overlap/pretraining
contamination не объявлять исключёнными. Никакого подбора порога/квот по dev исходам.

Все ranks обоих encoder/language arms сохранить до чтения dev gold для метрик.
Структурный audit qrels/IDs до inference раскрыт; это не unseen-label challenge.
Слово fresh означает только отсутствие прежних outcome evaluations в нашем проекте,
не гарантированное отсутствие benchmark в предобучении базовой модели.
Корейский arm проверяет перенос при сохранённом языке; bilingual interaction также
включает артефакты перевода. Это не полное причинное разделение языка и всех доменов.
No native-validity/answer-accuracy/NI/novelty claim. Gold не создавать/не исправлять.
Лимит GPU job1200s,одна попытка,partial traces при отмене не публикуются как full.
