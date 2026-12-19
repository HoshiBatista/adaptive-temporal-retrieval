# NC23 — ближайшие методы: фактическая доступность и границы сравнения

Проверены первичные публикации и реальные source URLs. Доступность нельзя вывести
из одного abstract. Bounded GETs выполнялись без авторизации,API keys,paid calls и
обхода TLS/auth; статусы и raw hashes сохранены. Это наблюдение по проверенным URLs,
не доказательство отсутствия кода или данных где-либо ещё.

| Источник | Наблюдение | Следствие |
|---|---|---|
|[Q-TIE](https://arxiv.org/abs/2609.23880), опубликованный GitHub URL|API404|Полная локальная репликация по этому URL заблокирована|
|[TempRetriever](https://arxiv.org/abs/2502.21024), DataScienceUIBK repository|Repository metadata200,size0,commit endpoint409;web page сообщает empty repository|Нет проверенного code/checkpoint release для полной репликации|
|LouisDo2108/temporal-nobel-prize mirror|HF dataset metadata401|Данные по этому endpoint не получены;cached search card не заменяет доступ и audit|
|[TDBench](https://github.com/ssoy0701/tdbench/tree/099092f11ce7e587c5b819a23fc52f34cc81fc13)|Pin099092f,source/data доступны; явного license file/IR qrel filename в tree нет|Нужны rights/evaluator/derived-task protocol,не готовая замена retrieval benchmark|

TempRetriever исследует query/document timestamps и temporal negative sampling;
сама такая идея не объявляется нашим приоритетом. Q-TIE выделяет временное условие
запроса в interval representation для отдельного temporal scoring. Наши relevance
experiments не являются автоматически репликацией этих архитектур или их таблиц.
Сравнение абсолютных scores без совпадения данных/backbones/evaluator недопустимо.

## Реальный аудит TDBench

Получены hash-pinned medical CSV,QA JSONL,evaluator source,README и tree. CSV содержит
301строку;формальная schema audit охватывает50QA records. В дополнительной проверке
формата декодированы все450JSONL records для подсчёта/типа полей;не объявляем их
полностью неоткрытым новым holdout. Raw содержимое/имена/медицинские строки не
переносятся в Git,не входят в отчёт,не использованы для обучения или модельной оценки.

Наблюдаемые QA поля: correct_rows,incorrect_rows,idx,op,qtype,questions,sql_for_db.
Есть projected answer/evidence rows и temporal columns Start/End. Это перспективные
данные для отдельного row-evidence task после проверки mapping/provenance,но отсутствие
готового IR qrel файла не означает отсутствия любой пригодной разметки. Текущая
схема не подтверждает document-version chains или независимую applicability семантику.
Из projected correct_rows нельзя без проверки получить точные релевантные документы.

Repository license metadata —null,license file не найден;права underlying data не
удостоверены публичностью GitHub. README требует отдельный LLM time verifier для
его answer/explanation protocol. Чужой evaluator/SQL не запускались,LLM judges и paid
APIs не вызывались. QA accuracy/time accuracy не подставлялись вместо nDCG10.
Это source/schema audit,не новый retrieval score; native-valid-time gate не закрыт.

## Выполнимый контроль

Вместо заявления недоступной репликации выполняется проверенный pinned TimelyRAG
automatic-alpha code path на **новом fixed128update encoder**. Это доступный метод
с опубликованным исходным ranking kernel и знакомой схемой,сравнение в согласованном
pool/tie/metric протоколе. Оно не воспроизводит полные TempRetriever/Q-TIE и не
объявляется новым независимым benchmark. [Отдельный протокол](nc23_reference_protocol.md).

[Machine-readable audit](../experiments/results/nc23_methods_audit_v1.json).
Воспроизведение без сети: `.venv/bin/python experiments/audit_nc23_methods.py --verify`.
`--acquire` допустим только для нового raw root,старые снимки не перезаписываются.
