# NC13: аудит реальных записей TempReason и ChronoQA

Проверены50author-train-L2 записей TempReason и50записей ChronoQA, заранее назначенных
development-аудитом из unsplit pool. Никаких новых test-файлов, моделей или judge API
не запускали. Это аудит данных, не измерение retrieval качества и не принятие benchmark.

## Источники и доступ

| Набор | Закреплённая версия | Получено | SHA256 scope |
|---|---|---:|---|
| [TempReason](https://huggingface.co/datasets/tonytan48/TempReason) |1646dea364ac667dd6098646da7d6638de00cc71|245760bytes|Только реально полученный prefix train_l2.json, не весь файл |
| [ChronoQA](https://github.com/czy1999/ChronoQA) |dba13ba1d39a2307cfb6b0b8ba1b723860c07c87|81920bytes|Только prefix chronoqa.json, не весь файл |

TempReason train_l2.json имеет размер165556775bytes по Content-Range; полный файл не
скачивался. Несмотря на расширение.json, записи идут JSONL. ChronoQA — JSON array,
размер полного JSON7088252bytes по закреплённому Git tree. Raw prefixes и derived first50
остаются в ignored data/raw/nc13_temporal_audit_v1. В Git только схемы/счётчики/хеши.
Неизменённые prefixes сохранены отдельно от разобранных JSON records.

## TempReason: что действительно есть

Во всех50записях: question/date/id — строки; text_answers — объект с массивом text;
fact_context/context/none_context — строки, neg_answers — массив. Ответов1или2;
во всех50 хотя бы один опубликованный ответ встречается в fact_context. Во всех50
fact_context содержит текстовые факты с конструкциями `from ... to ...`.

Это соответствует описанным авторами временным фактам `(s,r,o,t_start,t_end)`:
[paper](https://arxiv.org/html/2306.08952v1). Но в просмотренном JSON нет отдельных
структурированных valid_from/valid_until, document IDs, version links или passage qrels.
Текстовые интервалы относятся к фактам; нельзя без отдельного протокола объявить их
интервалами действия редакций документов. Поле date — временная опора вопроса,
не publication/ingestion metadata.

В [author code](https://github.com/DAMO-NLP-SG/TempReason) закреплена версия
67bfd396f84e6a268ebd237d04f6dc2538d715df. Просмотрены run_seq2seq_qa.py и
trlx/examples/tsqa/eval_t5_qa.py без исполнения: используется SQuAD EM/F1 по ответам,
не passage nDCG/Recall. Вторая программа содержит локальный абсолютный путь к metric
script, поэтому её нельзя считать готовой portable-командой оценки. Train/val/test-L2/L3
публично перечислены, но здесь прочитан только train-L2 prefix; subject/fact overlap
и official split semantics ещё не проверены по реальным полным файлам.

Карточка HF декларирует CC-BY-SA3.0. Это не лицензия нашего MIT-проекта и не разрешение
перелицензировать Wikipedia context. Raw тексты не распространяются этим коммитом.
Вывод: кандидат auxiliary temporal-fact reasoning; для versioned-document applicability
gate пока не пройден. Генерировать новые passage qrels нашей эвристикой не предлагается.

## ChronoQA: что действительно есть

Во всех50: question/question_date/answer, temporal_* descriptors, golden_chunks и
golden_chunks_urls. Есть дополнительные поля ref_prompt/reference_qa_list и nullable
original_question/event_name/event_time, которых нет в кратком README example.
Event-time явно заполнен в3/50записях; он не трактуется как valid time.

Число gold chunks:29записей с одним,18с двумя,2с тремя,1с четырьмя. Во всех50 число
URL совпадает с числом chunks. Это опубликованные evidence anchors, а не доказанная
полная разметка всех релевантных документов в полном retrieval corpus.

Закреплённый репозиторий содержит один JSON и CSV, без отдельного author train split.
Поэтому этот first50sample — development, не training и не новый held-out test.
README ссылается на отдельные300kpassages/ChromaDB и evaluator ChronoReflect. Этот корпус
не скачивался, evaluator/version/judge protocol пока не воспроизведены. Составлять
gold-only корпус из50anchors и выдавать его за полный benchmark было бы неверно.

README содержит MIT badge и отдельную секцию CC-BY4.0; LICENSE файла в закреплённом
tree нет. Зафиксирована заявленная data license, без переноса прав на исходные новости.
В просмотренных записях нет структурированных интервалов действия редакций и version
chains. Вывод: temporal multi-document QA candidate, не готовая valid-time проверка.

## Повторение и оставшийся gate

`uv run --frozen python experiments/audit_nc13_temporal_data.py --verify` повторяет
prefix hashes и все100schema records на CPU, без сети/моделей. Первичное ограниченное
получение данных требует явного --download и не перезаписывает готовый export.
[Счётчики/хеши](../experiments/results/nc13_temporal_data_audit_v1.json).

Оба источника теперь проверены по реальным записям. Для принятия нового исследования
ещё нужны соответствующие цели labels, официальные единицы разбиения/overlap и
сопоставимый evaluator. [Native valid-time gate](native_valid_time_acceptance.md)
остаётся открытым. Результат аудита сужает поиск подходящих данных и формулировку
доказанного вклада; он не заменяет эксперимент.
