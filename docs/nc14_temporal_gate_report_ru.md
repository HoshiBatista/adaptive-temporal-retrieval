# NC14 — фактический аудит оставшихся temporal-data кандидатов

Проверены50train queries и50train evidence records ChunQiuTR, revision
`392d6ec8d62de8256b3b45578f7b4484c22042ce`. Это schema/semantics audit,
не нейронный benchmark и не подтверждение document-valid-time способности.

| Проверка | Фактический результат |
|---|---|
| Query schema | qid/query/time_text/sort_key/no_event/template_id/type/target_sort_keys/pos_sids/orig_qid/orig_file/source |
| Evidence schema выбранных строк | sid/idx/text, унаследованный sort_key и source_work; все50текстов непусты |
| Queries | Все50текстов непусты; все50выбранных train-примеров имеют type=point |
| Число positive sids | 1:23;3:4;4:10;5:3;6:4;7:2;8:4 |
| Временная семантика | Reign/year/month event keys; target_sort_keys, interval/month-overlap supervision |
| Document validity | В проверенных строках не установлены периоды действия редакций, publication/transaction-time и цепочки их обновления |
| Официальный evaluator | Источник просмотрен в NC9; в NC14 не исполнялся; published pos_sids не заменялись нашими labels |
| Права | MIT для кода; digitized source texts/derived data требуют отдельного соблюдения Wikisource/CC BY-SA условий, MIT не переносится автоматически на raw texts |
| Решение | Не принят как benchmark document-valid-time; retrieval-метрики нового прогона TBD |

Получено80158байт split JSON,131072байт query-prefix и1048576байт meta-prefix.
Сохранены bytes/hashes отдельно; hash префикса не объявляется полным hash файла
8.55MB/24.69MB. Меньший начальный meta-prefix262144байт не содержал требуемой
train-выборки; он сохранён в отдельном исходном root, не перезаписан. Extended root
содержит93полных month entries; nested versions содержат как списки строк, так и
строковые metadata. `versions` в этой схеме не принят за доказательство цепочек
редакций с интервалами действия.

## Раскрытие экспозиции

Единый авторский queries JSONL смешивает официальные splits. В просмотренном
131072байт prefix разобрано369полных queries:272train,54val,43test. Для таблицы
отобраны первые50train без отбора по результату модели, но все369IDs сохранены
как exposed audit data в публичном manifest. Последующие эксперименты не должны
выдавать эти val/test IDs за новую нетронутую оценку. Этот аудит не меняет ongoing
TEMPO/NC13 split и не использует просмотренные labels для fit или выбора политики.
Ограниченная первая выборка point-запросов не характеризует всю коллекцию gap/window.

## Другой конкретный кандидат

[Re³ publication](https://aclanthology.org/2026.acl-long.1180/) описывает temporal
retrieval и Re² Bench. Прямая проверка указанного авторами `cjwyv/Re3` через GitHub
API вернула404. Это воспроизведённый access blocker; он не доказывает отсутствия
репозитория или непригодности неувиденных данных. Schema, license и official split
недоступных raw данных этой проверкой не подтверждены; corpus не скачивался.

## Итог gate

TimelyRAG/TEMPO/TimeQA/TempReason/ChronoQA и теперь реальные ChunQiuTR records
проверяют разные аспекты времени. Ни один просмотренный источник пока не принят
как публичный gold для «та же историческая дата после добавления реальной новой
редакции» с документными applicability/version-chain labels. Это точный blocker
эмпирического опыта, а не утверждение, что таких данных вообще нет.

Исследовательская задача не подменена event-time или answer-generation задачей;
собственные эвристические интервалы не становятся gold. Программные `as_of`, unknown
и `review_required` контракты остаются отдельным доказательством реализации.

[Публичный audit manifest](../experiments/results/nc14_temporal_gate_v1.json),
[author repository](https://github.com/xbdxwyh/ChunQiuTR/tree/392d6ec8d62de8256b3b45578f7b4484c22042ce),
[gate](native_valid_time_acceptance.md).

Повторная CPU-проверка без сети: `uv run --frozen python experiments/audit_nc14_temporal_gate.py --verify`.
При отсутствии локальных префиксов явный `--download` получает только bounded inputs;
raw записи не входят в Git. Проверка уже сохранённого export не обращается к Re³ API.
