# NC14 — новый кандидат с опубликованными версиями фактов

Публичный Adaptive Knowledge v6 получен по ссылке из
[VERITAS](https://www.mdpi.com/2227-7080/14/12/803). Архив8680647байт имеет SHA256
`d335c3ce8d317876adc8aa4a44364d6f1d7034a8160060bc313b6145492a52f9`, совпадающий
со статьёй и отдельным sha256-файлом релиза. Распакованный размер66703360байт;
сторонний код не запускался, файлы не извлекались на диск через tar paths.

Это более близкий кандидат, чем наборы только с датой вопроса: опубликованы fact
intervals, supersedes и evidence links. Но факт наличия полей ещё не закрывает строгий
gate независимой применимости редакций документов.

## Фактический аудит

| Проверка | Результат |
|---|---|
| Общий корпус |1052documents,2761chunks,1666evidence,3150fact versions|
| Metadata splits |1002train/999validation/999test; QA/gold content разобран только для первых50train|
| Выборка train50 |17en/17kk/16ru;12conflicting/11stable/9updated/9new/9unanswerable|
| Оригинальные labels |gold_evidence_ids, gold_fact_version_ids, gold_answers, query_time; не заменялись нашими метками|
| Cardinality evidence |29queries с1gold,12с2gold,9безgold|
| Ссылки и offsets |53/53evidence reference разрешены;53/53chunk-relative spans и content hashes совпали|
| Нативные fact chains |9supersedes refs разрешены;9/9old valid_to совпадают с new valid_from; old/new evidence различаются|
| Семантический риск дат |53/53выбранных gold facts имеют valid_from, равный published_at исходного документа; независимая applicability семантика не установлена|
| Document chain metadata |16из53связей ведут к document с previous-version ID; полного audit всех revision chains нет|
| Группы |variant_group_id=null у50/50;1000candidate item-ID stems по трём языкам,0cross-split stems; семантический overlap разных stems не исключён|
| Upstream code |URL из release README `ai-dar/axionai` через GitHub API404; official evaluator не исполнен|

Held-out строки просмотрены только на уровне item_id/split для структурного аудита;
их question/gold content не разбирался. Общий корпус прочитан как общий вход retrieval.
Train50 не является репрезентативным quality-аудитом всего релиза, human-validation
sample авторов отдельно не переоценивался. Результаты генерации/чужих методов из
error-analysis файлов не читались и не перенесены в наши таблицы.

## Что проверять до принятия

1. Развести publication date и реальную применимость. Равенство дат не доказывает
   ошибку, но также не даёт независимого подтверждения valid-time семантики.
2. Исключить annotation_item_id/annotation_role и query-specific gold references
   из inference-time features. Такие поля есть в metadata fact store; их наличие
   не доказывает утечку в статье, но наш адаптер не может использовать их как
   независимые дешёвые признаки без проверки происхождения.
3. Подтвердить документные version chains и границы интервалов по source metadata;
   неизвестные периоды не переводить автоматически в current/invalid.
4. Определить единицу grouping и retrieval qrels до нового held-out inference.
   QA/generation accuracy и retrieval по evidence IDs не объединять. Отдельный
   исторический probe авторов не найден как самостоятельный файл этого архива;
   его нельзя назвать воспроизведённым.
5. Проверить права на выбранные источники. Publisher указывает CC-BY4 для оригинальных
   annotations, а documents имеют собственные source-specific license labels и URLs.
   Кодовая лицензия и лицензия статьи не переносятся автоматически на все source texts.

Решение: источник сохранён как перспективный опубликованный fact-version кандидат.
Нейронный benchmark не запускался, независимая document-valid-time способность нашей
системы не объявлена установленной. Это конкретный следующий data/evaluator audit,
а не замена исходной задачи answer generation или собственным искусственным gold.

[Audit manifest](../experiments/results/nc14_veritas_audit_v1.json),
[public release](https://drive.google.com/drive/folders/1tIJFwwbB5G28UiHwcr6of-dJpyBanIhX).
CPU replay без сети: `uv run --frozen python experiments/audit_nc14_veritas.py --verify`.
При отсутствии локального архива явный `--download` ограничен12MiB; raw тексты,
аннотации и reviewer sheets не включены в Git.
