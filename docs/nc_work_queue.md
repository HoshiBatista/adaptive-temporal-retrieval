# Очередь нового исследовательского цикла — 2026-12-08

## NC27 completed and replayed after aggregation recovery

All10GPU jobs finished. Dense source−matched-other effect+.037415 has adjusted
CI above0, hybridCI includes0. Single-seed random dense is higher than source,
so source is not declared globally best. Original controller failed only at group
field lookup during final aggregation. Separate canonical-group recovery and full
CPU replay pass, original source/config/weights remain intact. Historical failed
status preserved. See artifacts/nc27_control_v1/completion.json and
[NC27 report](nc27_training_report_ru.md). No training remains active. NC28 is next
in the authorized plan, NC28–NC32 not yet executed.

## NC24–NC27,2026-12-19

NC24/NC25/NC26 development analyses completed and fully replayed. No new adaptive
quality advantage established. NC25 fresh GPU CE-stage timing completed2448operations,
all rank parity. NC26 learned candidate selection regresses against top25.
NC27 extended common-support training staged for10sequential241update GPU jobs.
Actual status lives at artifacts/nc27_control_v1/status.json. Controller records
per-job evidence commits, stops on errors, evaluates only after all ten finish.
Do not overwrite existing roots or start duplicate GPU jobs. NC28–NC32 remain
pending, reserve and NI/native-validity gates preserved. Follow the
[NC24–NC32 plan](nc24_32_research_hypotheses_ru.md).

## NC19–NC23,2026-12-19: пять последовательных направлений завершены

Факторный router-contract контроль, пять encoder-seed траекторий, два
alias-balanced matched-negative варианта, один base-anchor и доступный native
reference завершены и CPU-replayed. Все восемь новых neural fits выполнены на GPU.
Dense source−other +0,037227 подтверждён в коротком matched pilot; hybrid эффект
не установлен. Anchor улучшает известный KOdev на0,004536 относительно такого же
unregularized pilot; Company NI/сохранение качества не установлены. Native auto
ухудшает matched baseline на0,041659. Все818original/adapter parity checks проходят.

Полные Q-TIE/TempRetriever реплики блокируются проверенными источниками; аудит
TDBench не закрывает native-validity gate. Все новые когорты — development,
резерв2216queries/1370groups без новых neural outcomes. Новая policy не внедрялась.
GPU-очередь завершена, автоповторов нет. Следующий шаг требует выбора защищаемого
вклада/практического сценария, а не новых запусков по историческим pending entries.
[Общий итог и команды проверки](nc19_23_completed_report_ru.md).

## NC18,2026-12-19: проверка выбранного семейства роутеров завершена

Matched service recipe: 409router-fit queries,40900GPU CE pairs за111,86с,
408group-disjoint score queries/399groups. Три фиксированные Ridge candidates,
OOF-калибровка только по train, decisions зафиксированы до нового gold evaluation.
Все три primary98,3333%CI включают0; новый candidate не принят. Post-hoc label-free
аудит выявил184route flips на тех же409IDs при old known-date/top100 и service
unknown-date/top300 inputs; причинный вклад в качество отдельно не установлен.
Полный source/refit/threshold/freeze/gold replay проходит, старые2100HTTP traces
повторно проверены. Экономия времени измерена раньше,NI не установлено.

Новых GPU jobs/sweeps нет. Резерв2216/1370 сохранён; NI требует practical margin/N
и целевой популяции, их нельзя выбирать по увиденным CI. Для диплома фиксируется
граница изученного метода, положительная гипотеза адаптации не считается решённой.
[Отчёт, решение и воспроизведение](nc18_router_report_ru.md). Обновлённые Office
черновики: artifacts/thesis_nc18_v2,740tests passed/6optional skips. Старые pending
entries ниже исторические; не возобновлять по ним задачи автоматически.

## NC17,2026-12-19: пять направлений выполнены в доступном объёме

Редакционный аудит завершён. Новый pairedKO/ENtransfer592queries/375groups не
подтверждает positive transfer; три adjustedCI включают0. Matching deployment
precision pilot408train queries/399groups выполнен наGPU с исправленной HTTP
нормализацией; первый запуск сохранён. Зарезервированы2216queries/1370groups без
model outcomes. NI не запускать без обоснованного practical margin/N и оценки
переносимости variance на target domain. Native applicability семантика не
подтверждена, хотя date audit и восстановление прежнего archiveSHA завершены.
Новый Python3.14venv/cleanclone воспроизвёл CPU результаты с предоставленными
артефактами; новый physical host/GPU replay не выполнен. DOCX/HTML/PPTX обновлены,
живая репетиция и офисная visual review остаются открытыми. Требований вуза пока нет.

GPU свободен, фоновых очередей нет. [Итог и следующий шаг](nc17_completed_report_ru.md),
[воспроизведение/материалы](nc17_reproduction_report_ru.md). Исторические планы ниже
не являются разрешением автоматически повторять эксперименты или расходовать резерв.

## NC16,2026-12-19: продолжены пункты3–5

1. Candidate allocation409train queries,81800GPU CE pairs завершены/CPU-verified;
   обе primary97,5%CI включают0. Balanced policy не принята в сервис.
2. Confirmatory protocol/readiness готовы, но fresh cohort/practical NI margin/
   matched precision pilot не определены. Новый тест не запускался.
3. ЧерновикиDOCX/HTML и17slidesPPTX/offlineHTML собраны, manifests/structure/source
   replay проходят. Университетский template,PDF,офисная visual review и rehearsal
   остаются открытыми. Сценарий demo исправлен по фактическому UI/API.

Текущих GPU jobs/автоочередей нет. [Experiment](nc16_candidates_report_ru.md),
[confirmation gate](nc16_confirmation_plan_ru.md), [exports](nc16_thesis_export_report_ru.md).
Последующие подтверждающие запуски требуют закрытия gates, не повторения старых вопросов.

## NC15: ограниченные шаги1/2,2026-12-18

Расширенный аудит1002train QA и144native version links завершён/CPU-replayed;
document-validity semantic gate открыт, source TLS/evaluator404 блокеры описаны.
Train-only trigram fallback fit/calibration1675/383 и cached evaluation495+1101
завершены/CPU-replayed. На внешних данных policy сводится к zero-shot; на Company
теряет0,010209nDCG против tuned, matched-random advantage не установлен. Не внедрён.
Это retrospective diagnostic, не fresh confirmatory. Новое обучение/GPU jobs не
запускались. [Data audit](nc15_temporal_audit_report_ru.md),
[fallback report](nc15_fallback_report_ru.md). Только пункты1/2 текущего запроса.

## NC14,2026-12-18: согласование доказательств и диплома

Пользователь подтвердил все шесть шагов. Текст/вклад/методология и доклад согласованы
с NC9/NC13,79числовых положений сверяются с committed aggregates. Проверены реальные
train records ChunQiuTR и опубликованный fact-version релиз Adaptive Knowledge v6;
strict document-valid-time gate остаётся открытым, причины в отдельных audit reports.
Train-only precision pilot не выбрал NI margin и не стал новым confirmatory тестом.
Чистый clone без raw/models: новый minimal service venv,77tests/0skips и wheel smoke.
Полный worktree suite719passed/6optional skips, Ruff проходит. Границы вклада:
[brief](thesis/contribution_brief_ru.md), [план](nc14_thesis_strengthening_plan.md).

NC13 external завершён во всех трёх доменах; CPU replay и long-query диагностика
успешны. NC14 matched-budget900request HTTP workload также завершён и CPU-verified.
Качество оценивается по100уже наблюдавшимся queries, не по900независимым примерам.
Текущих GPU workers и deferred publishers нет; старые failed roots сохранены.
Итог, ограничения и следующие data/NI gates — [NC14 report](nc14_completed_report_ru.md).
Записи NC12 ниже исторические и не являются текущей очередью.

## NC12 terminal: сохранены результаты, очереди не работают

History801 завершён и независимо проверен. HSM достиг3600second cap; сохранены и
проверены23полных pretrained E5 блока,94208/213818документов. Politics не начинался;
controller завершился с ошибкой и не запустил1200request HTTP study. Ранее выполненный
18request CUDA smoke остаётся отдельной проверкой исполнения. Pooled внешних выводов нет.

[Терминальный manifest](../experiments/results/nc12_external_terminal_v1.json) фиксирует
статусы, hashes логов, готовый history и partial tensor inventory. Веса/данные не в Git.
Прежние live/waiting записи ниже исторические; автоматического продолжения нет. Следующий
технический шаг — диагностика замедления и явное продолжение с проверенным кешем и
новым completion root; переобучение/настройка по результатам history не разрешаются.

## NC12,2026-12-18: восстановление исполнения и настоящий adaptive HTTP

NC10 завершился ошибкой CE only_second на слишком длинном вопросе; NC11 правильно
заблокировал последующие этапы. Обе очереди terminal, старые roots не переписываются.
Новый longest_first вариант и источник кеша задекларированы в [NC12](nc12_protocol.md).
API adaptive/margin/random теперь интегрирован opt-in с точными N1 weights/recipe.
702CPU tests,21web tests и production build проверены; полномасштабные метрики pending.
Следить за nc12_external_v1/nc12_completion_v1 status.json, а не за старой очередью.
Нативные valid-time labels по-прежнему отдельный незакрытый вопрос. Новизна и
превосходство политики определяются проверенными сравнениями, не фактом интеграции.

## Последнее дополнение,2026-12-18: NC10 → NC11

Пользователь подтвердил все пункты завершения по порядку. NC10 full-corpus CUDA
ещё выполняется; следующие шаги подготовлены в [NC11 protocol](nc11_completion_protocol.md).
Controller ждёт внешний результат, делает CPU replay и затем один настоящий HTTP/GPU
замер. Допускается одно явно включённое продолжение исключительно после timeout с
проверкой cache hashes. Не менять frozen source до terminal status; прежний остановленный
SQLite NC9 не возобновляется. Доступный HTTP не содержит learned adaptive method.

Таблица требований/выводов и воспроизведение — [evidence matrix](thesis/evidence_matrix.md).
Разрыв с нативными valid-time labels остаётся открытым, критерии —
[acceptance gate](native_valid_time_acceptance.md). README/current status обновлены;
окончание нельзя выводить из плана: читать artifacts/nc10_external_v1/status.json и
artifacts/nc11_completion_v1/status.json. Автоматические commits/push разрешены только
для проверенных результатов и документов этой очереди. Исторические записи ниже
не отменяют новое прямое разрешение пользователя на NC10/NC11.

### NC9 terminal verification and authorized publication

- NC9 finished6/6, external state `stopped_by_user`.
  Both queues terminal; source freeze ended.
- Frozen inputs/artifact hashes, per-query metrics and conditional aggregate contrasts
  verified on CPU; see docs/nc9_completed_results.md and nc9_verification_v1.json.
- Raw data/weights excluded; no new neural inference.
  Native valid-time capability remains open.

## NC9 latest,2026-12-10

**Latest:** NC9 finished6/6and verified; external CPU history run stopped by user at
23:00:08Moscow. External supervisor/child12472/13452 and deferred finalizer14638 are
terminated; no automatic continuation/publication. Partial index kept outside Git,
0completed external domains. Source freeze ended. See [final report](nc9_completed_results.md)
and experiments/results/nc9_external_terminal_v1.json. Do not resume without new instruction.

All five follow-ups authorized. [Frozen workflow](nc9_protocol.md).

| Follow-up | Verified state |
|---|---|
|Data size vs optimizer updates|Complete6trajectories/12checkpoints; six size contrasts inconclusive, full-data step gains confirmed3/3|
|Stable training targets|Three-teacher comparison complete; superiority of mean-target policies unestablished|
|Temporal/version feature contribution|Six Ridge policies evaluated; all seven primary intervals include0|
|Fresh external confirmation|Downloaded/audited; execution stopped by user during BM25/history, no complete scores|
|Historical applicability/harm|Train-only TimeQA year probe complete; native valid-time capability still open|

[Audit report](nc9_audit_report_ru.md), [year-probe result](nc9_timeqa_year_probe_results.md),
[external confirmation protocol](nc9_external_protocol.md). All later historical queue
states are superseded by this entry and CURRENT_STATUS; do not infer completion from plans.

Пользователь подтвердил выполнение всего цикла. Эта очередь сохраняет все ветки,
включая незакрытые; положительный результат заранее не обещается.

| Ветка | Состояние | Результат / следующий шаг |
|---|---|---|
| Ближайшая литература | Первичная матрица готова | `nc0_related_work_ru.md`; расширять перед заявлением новизны |
| Метаданные/история доступа | Метаданные и Law audit готовы | `nc0_data_audit_ru.md`, `nc0_law_content_report.md`; Law — development, overlap/split-аудит финальной оценки ещё нужен |
| Fixed-K и потенциал | Train-only cached pilot готов | `nc1_cached_budget_report.md`; cached пары не считать GPU-временем |
| Полная абляция явной sibling-квоты | Завершено3/3 | `nc_full_quota_ablation_report.md`; hybrid:2 неустановленных снижения и1 скорректированное улучшение без квоты |
| Полное исключение source-record siblings | Завершено3/3 | `nc5_record_exclusion_report.md`; hybrid противA0:1ухудшение,1неустановленная разница,1улучшение; противno-quota все3интервала включают0 |
| Отдельная valid-time способность | Не установлена | Найти пригодную опубликованную разметку; если не поддерживается, обосновать ограничение |
| Новый выбор K | Development-пилот завершён6/6 | `nc2_budget_report.md`; full-политика не установила преимущество над matched random; свежая оценка и другие модели ещё впереди |
| Реальная стоимость selective-K | Fixed и две live-политики измерены | `nc3_selective_k_report.md`, `nc4_adaptive_latency_report.md`;6528 новых операций с реальными признаками, преимущество full-политики не установлено; полный поиск/API и другие модели не измерены |
| Бюджет в миллисекундах | NC6 завершён | `nc6_latency_cost_report.md`;8232GPU операции, cost MAE ниже в2.6–2.9раза, преимущество routing-качества не установлено; live adaptive overhead не измерен |
| Нелинейная gain-политика и дополнительные holdout-группы | NC7 завершён10/10 | `nc7_nested_replication_results.md`;815запросов/798групп, все4скорректированных интервала включают0; преимущество Forest не установлено |
| Новый финальный/внешний тест | Зарезервирован, не открыт | Сначала overlap, мощность и заморозка метода; TEMPO Law35 уже audit/development |
| Сопоставимые сильные baselines | Частично выполнено ранее | Зафиксировать подходящие компактные backbones/метрики, раскрыть неполную репликацию статьи |
| Итоговый диплом/защита | Текст есть, финальная сборка впереди | Сохранить последние3–4 недели, не выдать план за выполненное исследование |

## Архив GPU-очереди

Пользователь10декабря2026 явно разрешил продолжить NC7. Добавление к протоколу:
`nc7_resume_protocol_20261210.md`. Новый root `artifacts/nc7_resume_20261210_v1`,
старые остановленные попытки не меняются. Завершено10:28:17МСК, все3новых jobreturncode0,
все10пар готовы, GPU свободен. Supervisor1558/child1566 больше не активны.
Лог `artifacts/research_nc7_resume_20261210/worker.log`; текущий статусfinished в новом root.
Код/добавлениеa76c7be, source freeze завершён. Старый status stopped_by_user исторический.
Экспорт `experiments/results/nc7_nested_replication_v1.json` и report проверены по хешам
и полному pooled CPU replay.7готовых пар не переобучались. Не запускать новые
исследовательские этапы сверх этого продолжения без отдельного указания.

NC7 остановлен пользователем2026-12-09 в14:23:55МСК. Supervisor2831 и активный
child5558 завершены, GPU освобождён.7пар сохранены,8-я частично,2не запущены.
Не возобновлять исследования без нового явного указания пользователя.
Статус `artifacts/nc7_nested_replication_v1/status.json`, общий лог
`artifacts/research_nc7_20261209/worker.log`, GPU job логи
`artifacts/nc7_nested_replication_v1/outer{1,2}_{inner0..3,outer}.log`.
Исходный код/протокол4d6f25b и все артефакты сохранены. Source freeze снят после
остановки. Серия незавершена; общего pooled aggregate нет. Статус stopped_by_user.
Первый блок411запросов экспортирован отдельно в `nc7_outer1_descriptive_v1.json`
под experiments/results; отчёт `nc7_outer1_descriptive_report.md`. Inventory всех
7полных пар и частичного E5-чекпоинта — `nc7_interrupted_manifest_v1.json`.
Экспорт не содержит weights/raw dataset; все hashes/CPU replay проверены.

NC6 завершился2026-12-08 в21:50МСК,8232операции, примерно14минут; GPU свободен.
Исторический worker PID9735 больше не активен. Лог
`artifacts/research_nc6_20261208/worker.log`, статус
`artifacts/nc6_latency_cost_v1/status.json`. Код/протокол2525759, source freeze завершён.
Экспорт `experiments/results/nc6_latency_cost_v1.json` проверен по хешам и полному
CPU replay; отчёт `nc6_latency_cost_report.md`. Это cost trace replay,
feature/router/fast/API расходы не включены.

NC5-очередь завершилась2026-12-08 в20:45:54МСК, все3returncode0, примерно61минуту.
Исторический supervisor PID7510, первый child PID7519 больше не активны.
Статус `artifacts/nc5_record_exclusion_v1/status.json`, логи
`seed{seed}.log` в том же каталоге; worker log
`artifacts/research_nc5_20261208/worker.log`. Source/protocol/configs зафиксированы
коммитом167682a. Source freeze завершён вместе с очередью; GPU свободен.
Автоэкспорт `experiments/results/nc5_record_exclusion_v1.json` проверен по хешам
и точному CPU-воспроизведению12парных сравнений. Отчёт `nc5_record_exclusion_report.md`.

Очередь завершена 2026-12-08 в18:06МСК, все3 returncode0. Статус — `artifacts/nc_full_quota_v1/status.json`, лог каждой seed —
`artifacts/nc_full_quota_v1/seed{seed}.log`. Очередь прекращается на ошибке/дрейфе,
не перезаписывает существующие запуски. После всех3 успехов экспортирует агрегаты
в `experiments/results/nc_full_quota_v1.json`. Наличие файла результатов не заменяет
проверку статуса и воспроизведения сравнений. Новые held-out задания автоматически
эта очередь не запускает.
# NC8 execution update — 2026-12-10

**Latest:** NC8-C finished19:26:05Moscow, six jobs successful,35min27s; all hashes
and full CPU replay verified, targeted3tests passed. GPU idle, source freeze ended.
[Results and limits](nc8_ce_size_results.md). Earlier launch notes below are historical.

User authorized all five research-strengthening workstreams. Earlier restrictions
on starting stages beyond NC7 are historical and superseded by this instruction.

- Completed: public source/protocol audit and retrospective train-only target/power
  diagnostic. Evidence and limits: [NC8 report](nc8_evidence_report_ru.md).
- Prepared: [controlled CE-size study](nc8_ce_size_protocol.md), six sequential CUDA
  fits on existing data, no new final exposure. Launch requires committed clean plan/code.
- Launched after74055fb: supervisor8957, start18:50:37Moscow; first CE training
  confirmed on CUDA. Status `artifacts/nc8_ce_size_v1/status.json`, general log
  `artifacts/research_nc8_20261210/ce_worker2.log`. GPU queue autoexports after six
  successful jobs;35–50min estimate,90min maximum. Freeze its code/config/protocol.
- Open: approved TempRAGEval access, corpus resources/rights, native valid-time labels,
  reserved-domain overlap/group audit, evaluator parity, frozen external contrasts and
  justified power/NI margin. Do not equate these pending gates with completed research.
