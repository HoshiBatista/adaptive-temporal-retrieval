# Нативная историческая применимость: критерий закрытия

NC15 расширил аудит Adaptive Knowledge v6 до всех1002train QA и всего version graph:
144/144ссылки редакций разрешены в том же языке/family,855/855train gold facts
начинаются в published_at источника. Структурные chains подтверждены, независимая
applicability семантика — пока нет; official-source TLS и evaluator404 блокеры
зафиксированы. Held-out QA/gold не декодировались. [Расширенный отчёт](nc15_temporal_audit_report_ru.md).

Это оставшийся исследовательский пробел, а не новый положительный результат.
Локальные данные уже проверены в [NC9 audit](nc9_audit_report_ru.md):

| Кандидат | Доступные опубликованные метки | Чего не хватает для проверки применимости версии |
|---|---|---|
| TimelyQABench | passage relevance, insertion strings | Insertion не задаёт интервал действия редакции |
| TEMPO history/hsm/politics | gold document IDs, text | В нативной схеме нет valid/event/publication полей |
| TimeQA human train | answer spans, вопрос с датой | `from/end` — символьные смещения, не validity intervals |
| TempReason train-L2, NC13 первые50строк | question/date, answer sets, интервалы фактов в text context | Native fact time; нет document-version chain/structured validity/passage qrels |
| ChronoQA, NC13 первые50строк unsplit development | query, answer, gold_chunks/URLs, иногда event_time | Нет document applicability; полный корпус/официальный split/evaluator и противоречивые права требуют проверки |
| ChunQiuTR NC14 actual50train queries/50train records | pos_sids, reign/year/month sort keys; event time | Нет установленных document-validity chains; mixed-prefix val/test IDs явно отмечены exposed |
| Adaptive Knowledge v6 / NC14 train50 | fact intervals/supersedes/gold evidence IDs, document previous-version metadata | Самый близкий просмотренный кандидат; даты совпадают с publication, независимая applicability семантика и evaluator ещё не подтверждены |

Пригодный следующий набор должен позволить независимо от результата нашей модели
разрешить документ, цепочку редакций, дату вопроса и опубликованную временную метку
применимости. Если такого поля нет, нельзя извлечь «gold validity» нашей же эвристикой
и затем объявить измеренной её точность. Ручная частная разметка не заменяет основной
публичный benchmark. Проверка не требует утверждать, что подходящих данных нигде нет.

До нового прогона необходимо закрепить источник/revision/лицензию, доступность полей,
официальные splits/evaluator и точную измеряемую семантику. Разделить valid/event time
и publication/ingestion time. Неизвестный интервал хранить как unknown, не как current.
Группировать запросы и версии без обращения к тестовым исходам; задать baseline,
метрику, статистическую единицу и correction family до открытия новых исходов.

Предлагаемые проверки после прохождения этого data gate:

1. Evidence retrieval при исходной дате вопроса с опубликованными relevance judgments.
2. Та же историческая дата после добавления более поздних редакций: доля потери ранее
   корректного свидетельства и ранговые изменения. Требуются реальные version links;
   случайные distractors не считать имитацией обновления с доказанной валидностью.
3. Current-запросы и unknown-случаи оценивать отдельно, без переписывания qrels.
4. ChangeImpact оценивать только как conservative `review_required`, пока нет отдельных
   меток истинности ответа. Изменение цитаты не доказывает неверность ответа.

До этого в дипломе допустимы выводы об evidence relevance, переносе и программных
контрактах. [TimeQA year probe](nc9_timeqa_year_probe_results.md) показывает чувствительность
к году в лексическом запросе, а не способность сохранять valid-time после обновления.
Существующие `as_of`/unknown/ChangeImpact тесты подтверждают отдельные сценарии программы.

Новый внешний результат NC10, даже положительный, не закроет этот data gate автоматически.
Это ограничивает формулировку вывода диплома; обновлённая таблица требований препятствует
подмене исторической применимости общей релевантностью.

NC13 проверил100реальных записей двух кандидатов с byte hashes, pinned revisions,
минимальными downloads и отдельными неизменёнными raw prefixes. Протоколы и лицензии
не объявлены готовыми по одному README. Детали: [data audit](nc13_temporal_data_audit_ru.md).
Ни один кандидат не принят как новый основной benchmark; data gate остаётся открытым.

NC14 дополнительно проверил реальные ChunQiuTR records и доступ к Re³ API (404).
Доказательств для принятия document-valid-time benchmark не получено; нейронная
оценка исторической применимости заблокирована именно этим gate. Подробности и
раскрытие369mixed-prefix IDs: [новый аудит](nc14_temporal_gate_report_ru.md).

Позднее в NC14 получен hash-pinned публичный релиз Adaptive Knowledge v6 и проверены
50train QA вместе с corpus/fact/evidence связями. Найдены реальные опубликованные
fact intervals и supersedes; это существенное уточнение доступности данных. Однако
строгий document-valid-time gate пока не закрыт: нужен semantic/provenance audit,
защита от annotation-derived inference features и проверка evaluator. Даты публикации
не объявлены датами применимости автоматически. [Фактический отчёт](nc14_veritas_audit_report_ru.md).
