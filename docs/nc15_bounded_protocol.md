# NC15 — аудит редакций и защита от отрицательного переноса, не более часа

Начало работ: 2026-12-18 18:22 UTC. Лимит пользовательского задания — один час;
после 19:22 UTC новые работы/прогоны не запускаются. Без обучения энкодеров,
загрузки моделей, повторного открытия test447 или изменения прежних результатов.

## 1. Данные с редакциями

Углубить аудит уже закреплённого SHA256 Adaptive Knowledge v6: весь общий корпус,
связи редакций с учётом языка и family, все train QA; validation/test QA и gold
не декодировать. Проверить разрешение evidence/fact links, интервалы,
совпадение valid_from/publication, annotation-derived metadata, corpus snapshots.
Не выводить исходные тексты и не перераспределять права на источники.
Ограниченная проверка трёх пар source URLs и upstream evaluator; TLS/access
ошибки — блокер проверки, а не доказательство отсутствия источников.
Принятие native-validity benchmark требует независимого происхождения интервалов;
одни корректные ссылки не закрывают semantic gate. Нейронный benchmark при
незакрытом gate не запускать. Сохранить результат и CPU replay.

## 2. Предварительный fallback

Это новый **ретроспективный диагностический** анализ после наблюдения NC13:
причинный языковой эффект, новизна и confirmatory superiority не заявляются.

Одна зафиксированная политика, без sweep: NFKC/casefold, digits→#,
character-trigram vocabulary на 80% Company training groups. Отдельные 20%
training groups определяются SHA256(`1729:nc15:<minimum-group-ID>`) mod5=0.
Threshold — нижний 5%-квантиль доли известных триграмм на этих calibration queries
(NumPy quantile method=lower). При пустой сигнатуре или score<threshold выбрать
исходный zero-shot hybrid; иначе tuned hybrid. Никаких relevance labels, validation,
test, source/domain IDs или post-retrieval scores в обучении/решении.
Отдельный простой контроль — преобладающий Unicode script, выученный только на
fit queries, с правилом большинства alphabetic chars. Он не выбирается по исходам.

Сначала записать train-only model и решения на query text, затем читать cache
outcomes. Исходная Company validation495 и external1101 уже наблюдались.
Сравнения: always-zero, always-tuned, fallback, script control, random expectation
при той же доле tuned отдельно для каждого evaluation domain. Метрики nDCG10,
Recall10/100; парные group bootstrap2000/1729, 95% интервалы только exploratory.
Не объединять corpora/hardware recipes в одну primary metric. Равный route fraction
не доказывает равный runtime; новый inference/latency не измеряется. Проверить
hashes исходных verified caches и соответствие моделей; несовместимость явно
раскрыть или блокировать сравнение. Полные решения/model vocabulary — ignored artifacts.

Успех действий: проверяемый аудит, воспроизводимый train-only pilot, тесты,
честный отчёт и отдельные milestone commits; положительный научный результат
не является условием завершения. Fresh confirmatory data остаётся отдельной задачей.
