# NC14 — итог усиления диплома и исследования

Пользователь подтвердил все шесть шагов; результаты включены в main отдельными
milestone commits. Исходные экспериментальные артефакты и исторические source commits
сохранены. Это завершение согласованных действий, не заявление о доказанной общей
новизне или положительном решении всех исследовательских гипотез.

| Шаг | Проверенный результат | Доказательство |
|---|---|---|
|1. Единая исследовательская история|Аннотация RU/EN, введение, обзор, метод, результаты, заключение и доклад согласованы;79числовых guards проходят|docs/thesis; вклад и evidence matrix|
|2. Границы вклада|Три ближайшие работы добавлены по первоисточникам;60references;4source/protocol пары проверены; local fixation отделена от remote publication|contribution_brief_ru.md; nc14_provenance_v1.json|
|3. Независимый перенос и ошибки|Все1101queries/1097groups и3домена завершены/CPU-verified; разбор candidate misses и симметричных регрессий|nc13r_external_v1.json; nc14_external_errors_v1.json|
|4. Temporal data gate|Фактические train records ChunQiuTR и hash-pinned Adaptive Knowledge v6 просмотрены; raw не опубликован; семантические/access/annotation риски записаны|дваNC14audit reports/manifests|
|5. Практическая адаптация|Train-only precision pilot и900реальных GPU HTTP requests с одинаковыми CE counts adaptive/shuffled; gold/source replay|nc14_precision_pilot_v1.json; nc14_matched_http_verification_v1.json|
|6. Воспроизведение|Новый minimal venv и отдельный clean clone:77tests/0skips + standalone wheel; исторический CPU replay1101/1200/32успешен|fresh-install/clean-clone/frozen-replay exports|

## Что показали новые измерения

- Внешний P1 отрицательный: ΔnDCG10−0,014989,98,333%CI[−0,022520;−0,006604].
  Положительный T1 внутри исходного синтетического источника не равен общему переносу.
- Внешний P3 router-minus-same-rate-random +0,000850,98,333%CI[−0,004957;+0,006955].
  Преимущество не установлено; отсутствие эффекта не доказано.
- 243из1101queries не имеют published positive в head100,166не имеют его в fast pool.
  Fused перестановка имеет299улучшений/303регрессии/499ничьих; Recall100 тот же.
- Длинные запросы:24long+8short controls, head-tail Δ+0,018424,
  95%CI[−0,005629;+0,057296]. Результат exploratory и не меняет frozen policy.
- Новый HTTP: adaptive/shuffled5800CE-пар на100requests, global10000; средние
  времена workload25,207/25,242/33,953с. Качество adaptive−global Δ−0,005933,
  95%CI[−0,020738;+0,009168]. Это экономия в указанной нагрузке, не доказанное NI.

## Какие научные утверждения ещё не закрыты

**Неухудшение качества и преимущество адаптации.** Практический NI margin и подходящая
свежая confirmatory выборка не определены. Ранее наблюдавшаяся validation не становится
новой из-за900requests. Train-only pilot даёт planning sensitivity, не выбор удачного
margin и не гарантированную мощность другого deployment/domain.

**Нативная применимость редакций.** У нового публичного релиза действительно есть
fact intervals/supersedes/evidence IDs. Но в53выбранных gold facts интервалы начинаются
с published_at источника; независимая document-valid-time семантика не подтверждена.
Annotation-role/item metadata не допускается как независимый inference feature;
code/evaluator по указанному адресу во время аудита недоступен. Полей в JSON недостаточно,
чтобы объявить уже выполненным historical-after-update benchmark. Цель не подменена
генерацией, датой события или собственным искусственным gold.

## Проверки и публикация

Полный набор после merge и установки явной dev-зависимости HTTP-клиента:
719passed,6optional skips,1existing SQLAlchemy warning. Ruff check/format проходят.
Дополнительные thesis guards13passed; source/gold/runtime replay проверяет реальные
артефакты. Web/source endpoints не менялись, прежние web21tests/build не повторялись.
Новый minimal-service CI job добавлен; remote CI success здесь не заявляется.

Все GPU workloads и supervisors завершены, GPU compute-process list пуст. Автоповтор,
новое обучение или отложенный publisher не запланированы. Raw/model/полные traces
остаются ignored; symlinks на сохранённые NC14 inputs/logs ведут к отдельному worktree.

Основные отчёты: [external](nc13_completed_report.md), [ошибки](nc14_external_error_report_ru.md),
[HTTP](nc14_matched_http_report_ru.md), [precision](nc14_precision_report_ru.md),
[воспроизведение](nc14_fresh_install_report_ru.md),
[вклад](thesis/contribution_brief_ru.md), [gate](native_valid_time_acceptance.md).
