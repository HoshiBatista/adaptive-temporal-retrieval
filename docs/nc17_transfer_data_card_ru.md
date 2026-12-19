# Ko-StrategyQA: фактический аудит перед парной оценкой

Проверены pinned releases taeminlee conversion@7cececfcc209fc836e08d6ab7584cba776847cfa,
NomaDamas publisher@de5802f5200fdb48b93c9d900f9913a094bded88 и
MTEB data@315b000dfa35ba4713d2a266d204e68f8ac80687. Около20MB inputs скачаны
явно, с ограничениями размера; raw не включён в Git. Реальные записи использованы
для schema/reference audit, нейронные оценки до фиксации протокола не считались.

| Свойство | Проверенный результат |
|---|---:|
| Полный корпус в каждом языке |9251documents, одинаковые IDs|
| Общий набор queries в каждом языке |2833, одинаковые IDs|
| Evaluated conversion dev |592queries/1145binary positive qrels|
| Исходные вопросы этих unit queries |375roots, все разрешены в publisher dev dictionary|
| Bootstrap groups после roots/templates |375|
| Parent dev dictionary |490questions; conversion subset не равен всем490|
| Train judgments |4377;2ссылки на отсутствующие train query IDs|
| Dev dangling links/duplicate query-doc pairs |0/0|
| Train/dev query-ID overlap |0|
| Первые50доступных train queries |50/50с Hangul; schema проверена без публикации текста|
| Точные совпадения с Company train queries |0вko и0вen|
| Точные совпадения text с Company corpus |0вko и0вen|

Корейские corpus/query/qrel records byte-value-equivalent соответствующим MTEB
Parquet records; LFS SHA256 файлов проверены по upstream tree. Dev cardinality
positives:211queries×1,240×2,118×3,17×4,5×5,1×7. Все592queries имеют positive.
Два orphan train references сохранены без исправления; этот train не используется
для fit. Dev references разрешаются полностью, ни один неудобный dev query не удалён.

QID suffix `_N` — варианты исходного вопроса; соответствие375root IDs проверено по
publisher dictionary. Их нельзя считать592независимыми вопросами. Также соединяются
дубли нормализованных/number-masked текстов любого языка, без relevance outcomes.
Точный overlap не исключает семантические пересечения или contamination предобучения.

## Права, перевод и оценка

[Publisher card](https://huggingface.co/datasets/NomaDamas/Ko-StrategyQA) декларирует
Apache2.0 и машинный перевод DeepL. Conversion card своей лицензии не называет;
просмотренный MTEB task metadata указывает CC-BY4.0. Это различие записано, не
подменено кодовой лицензией нашего проекта. Исходные Wikipedia materials сохраняют
свои права; ни тексты, ни чужой evaluator не перераспределяются. Агрегаты не являются
юридическим заключением о допустимости любого последующего использования.

MTEB task source `mteb/tasks/retrieval/kor/ko_strategy_qa.py` прочитан из tree
ad3f0157562c5feec74c56ea0371cda74edee43d (tree object, не выдуманный publication timestamp).
В нём основной score nDCG10,dev,Korean; task указывает более раннюю conversion revision
d243889a3eb6654029dbd7e7f9319ae31d58f97c. Наши Korean records совпадают с pinned
MTEB data snapshot, English — парный diagnostic arm обновлённой conversion. Внешний
код не выполнялся. Kiwi hybrid не выдаётся за полную official leaderboard reproduction.

Этот набор позволяет проверить дообучение в другом корпусе при сохранённом корейском
языке и провести парный English control. Он не содержит native document-validity
labels и не доказывает понимание времени. Автоматический перевод ограничивает
причинную интерпретацию разности языков; качество перевода отдельно не подтверждено.

[Audit manifest](../experiments/results/nc17_transfer_audit_v1.json),
[pre-outcome protocol](nc17_transfer_protocol.md).
