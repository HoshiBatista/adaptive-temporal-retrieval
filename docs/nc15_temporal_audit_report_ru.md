# NC15 — расширенный аудит реальных редакций

Проверен прежний hash-pinned Adaptive Knowledge v6: весь общий корпус и все
1002 train QA (334 на каждом из en/kk/ru). Validation/test QA и gold не
декодировались; для них проверены только item ID/split. Исходные annotations
не исправлялись, human-validation/error-analysis исходы авторов не читались.

| Проверка | Измеренный результат |
|---|---:|
| Документы с upstream version ID |254|
| Группы `(язык, family)` |110|
| Ссылки на предыдущую редакцию |144|
| Разрешены в том же языке и family |144/144|
| Предыдущая публикация строго раньше новой |144/144|
| Содержимое редакций различается по hash |144/144|
| Циклы |0|
| Train gold evidence: ID/span/hash/document link |855/855 для каждой проверки|
| Train gold facts: active at query, open-ended |855/855|
| Train gold facts: `valid_from == published_at` evidence source |855/855|
| Train supersedes: ссылки и совпадающие границы |201/201|
| Gold facts связаны с annotation_item_id текущего train вопроса |855/855|
| Train вопросы без gold evidence |249|
| Evidence опубликован позже train query_time |0/855|

Размеры language-specific families:82 по2редакции,22 по3,6 по4. Ключ включает
язык: одинаковый upstream ID в ru/kk не должен молча перезаписывать запись.
Train conditions: stable252/new198/updated201/conflicting102/unanswerable249.
Проверка ID stems не нашла cross-split групп, но семантические пересечения
разных stems не исключены. Нулевые qrels требуют отдельной abstention-оценки;
они не превращались в обычные запросы с nDCG=0 для neural benchmark.

## Решение о пригодности

Структурная часть значительно сильнее предыдущего train50 аудита: в корпусе
действительно есть разрешимые различающиеся редакции. **Семантический gate пока
не закрыт.** Во всех855 train gold facts начало действия совпало с publication
источника. Это не доказывает ошибочность дат, но независимая document applicability
из этого не следует. Статья описывает fact-version intervals, а не отдельную
проверенную разметку юридического вступления редакций в силу:
[VERITAS, §3.2.4](https://www.mdpi.com/2227-7080/14/12/803).

Выбранные по SHA256 document ID три пары из разных family дали6URL. Все6запросов
заблокированы TLS certificate verification (`self-signed certificate in certificate
chain`); проверка сертификатов не отключалась. Дополнительная проверка с системным
CA и web-доступом также не дала источник. Это ограничение доступа в этой среде,
а не вывод о доступности сервера для всех. GitHub API upstream code снова вернул404;
official evaluator не исполнен. За один час эти блокеры нельзя превратить в
корректный полноценный temporal benchmark.

Все855 gold fact links содержат query-specific annotation_item_id;753помечены
role=gold,102 — иной ролью. Наличие metadata не является доказательством утечки в
чужой статье. Наш безопасный projection допускает только chunk_id/document_id/text,
проверен на2761chunks, исключает fact store, annotation_role и gold references.
Он не выводит временные интервалы по publication и не вводит новую разметку.

Нейронная оценка historical-after-update не запущена: passage retrieval можно
разработать отдельно, но оно не станет доказательством valid-time применимости.
Следующий необходимый шаг — независимое подтверждение происхождения дат и
доступный evaluator либо другой опубликованный источник с подходящей семантикой.

## Воспроизведение

```
.venv/bin/python experiments/audit_nc15_temporal.py --verify
.venv/bin/pytest -q tests/test_nc15_temporal.py
```

Результат: [nc15_temporal_audit_v1.json](../experiments/results/nc15_temporal_audit_v1.json).
Replay без сети проверяет закреплённый архив, повторяет corpus/train audit,
проверяет script/protocol hashes и сохранённый access log. Сетевой access log
в ignored artifacts; offline replay не заявляется повторной проверкой доступности.
Первый локальный export с несовпадением JSON integer/string keys сохранён отдельно
в artifacts; итоговый export после исправления успешно воспроизводится.
