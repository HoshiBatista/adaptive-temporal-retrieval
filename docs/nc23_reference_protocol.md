# NC23 — доступный временной reference path и аудит ближайших методов

Предварительно Q-TIE по опубликованной ссылке недоступен, TempRetriever repository
пуст, Nobel mirror metadata требует доступа. Зафиксировать реальные HTTP ответы
и source hashes повторяемым ограниченным audit,не объявлять глобальное отсутствие.
TDBench доступен:pin099092f11ce7e587c5b819a23fc52f34cc81fc13,проверить50medical QA,
schema/лицензию/splits/evaluator без исполнения SQL/чужого кода/LLM/API keys.
Публичность не заменяет права или пригодность relevance labels. Ни один недоступный
метод не считается воспроизведённым. Raw/code остаются ignored.

Доступный контроль — прежний reviewed TimelyRAG source5213a0c,неизменные auto-alpha
helpers на **новом fixed128update reference encoder** NC20. Это новый matched
backbone/development score control,а не whole-paper replication или новое изобретение
temporal reranking. Source/manifest pin проверяется до загрузки reviewed helpers.

Все409official-train score IDs/399groups фиксированы NC20,новые модели не обучаются.
RRF60sparse+dense300scorevector из сохранённых embeddings, затем top100/native reversed
NumPy argsort и неизменный automatic kernel. Одинаковый native base pool используется
в обеих arms,никаких альтернативных qrels или document applicability меток нет.

Primary: known benchmark query insertion auto−native base,95%group bootstrap2000/1729.
Secondary unknown-insertion case только описательный; реальный свободный HTTP не
получает дату из QA. Все document event timesunknown, insertion остаётся insertion.
Исходный native tie order отличается от ID ascending прежних encoder pilots:
пары считаются внутри этого reference comparison,не между несовместимыми таблицами.

До score-gold access сохраняются ranks/diagnostics. Для каждого query/date case
оригинальный evaluate_2stage останавливается на первом metric boundary,сравниваются
auto top10. Dummy sentinel[-1] нужен только для входа в callback,не является qrel и
не оценивается. Любой вызов rerank_with_alpha_grid запрещён отдельным guard. Real
query oracle не выполняется даже с пустыми labels. Unit tests проверяют остановку
и восстановление namespace при ошибке. Проверены3synthetic cases до настоящих ranks.

CPU replay повторяет source/embedding/native ranking/adapter-original parity,
исходный published gold,пулы и quality CI. Native validity,NI,production latency,
fresh confirmation и SOTA не заявляются. Время/стоимость новых LLM не измеряются.
