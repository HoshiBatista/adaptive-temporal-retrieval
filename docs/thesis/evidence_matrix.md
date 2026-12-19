# Карта утверждений и доказательств

| Утверждение | Источник | Область вывода / ограничение |
|---|---|---|
| Дообучение E5 и глобальное слияние улучшают основной поиск | FC / final_cuda_report.md | TimelyQABench, test447 с исторической экспозицией M4.26 |
| Есть перенос на другие домены | cuda_followup_transfer_report.md | Три домена того же синтетического источника, не независимый реальный benchmark |
| Больше шагов полной модели помогают | nc9_completed_results.md | Три seed, фиксированный E5, ранее наблюдавшиеся409queries/399groups |
| Эффект размера при равных шагах | nc9_completed_results.md | Преимущество не установлено; отсутствие эффекта не доказано |
| Обучаемый роутер превосходит простые контроли в development | NC7/NC9/NC10 router diagnostic | Не установлено; усреднение целей, семантические признаки и штраф за вред не дали подтверждения |
| Внешний роутер против random expectation той же доли CE | NC13r external | P3 Δ+0,000850,98,333%CI[−0,004957;+0,006955]; преимущество не установлено, равные ms не проверялись |
| Новый независимый перенос | NC13r external | CPU-проверены1101queries/1097groups; P1 отрицательный, P2/P3 неубедительны; BM25S/longest_first вариант, не official reproduction |
| Независимый корейский перенос и paired языковой контроль | nc17_transfer_report_ru.md |592queries/375groups, parallelKO/EN9251docs; KO/EN tuning effects и interaction имеют adjustedCI, включающие0; positive transfer/causal language effect не установлены |
| Защита от отрицательного переноса по query support | nc15_fallback_report_ru.md | Retrospective train-only pilot: external policy совпадает с zero-shot, Company trigram fallback ухудшает mean; новая независимая проверка и преимущество над matched random не установлены |
| Равный размер пула, баланс sparse/dense | nc16_candidates_report_ru.md |409previously observed train queries/399groups;81800CUDA CE pairs; primary family2 не установила улучшение Recall100 или downstream nDCG10; сервис не менялся |
| Задержка HTTP-запроса | nc13_gpu_and_api_report.md / nc13_api_verification_v1.json | Измерено1200HTTP requests:6методов ×100validation ×c1/c2; warm loopback, фиксированный порядок, startup отдельно |
| Обучаемый роутер помогает в live HTTP | NC13 API, первичный grouped contrast | Δ+0,005080 CI[−0,007242;+0,017788] против same-rate random expectation; преимущество и non-inferiority не установлены |
| Контроль реального одинакового числа CE calls | nc14_matched_http_report_ru.md / verification export | 900requests,3counterbalanced blocks; adaptive/shuffled5800pairs vs global10000; quality N100/99groups, NI не установлено |
| Вариативность качества конкретной deployed policy | nc17_precision_report_ru.md / precision_http_v2 |408train queries/399groups disjoint model/router fit; adaptive-global−.009065, exploratory95%CI ниже0; это precision pilot, не NI; target-domain variance transfer не подтверждён |
| Согласование обучения и сервисного контракта роутера | nc18_router_report_ru.md / router_v1 |409fit против408score queries,40900новыхCUDA CE pairs; primary family3 не установила преимущество. Post-hoc label-free audit:184route flips на тех же409IDs при старых/сервисных features; causal quality effect не выделен |
| Факторные причины router contract drift | nc19_contract_report_ru.md | Дата/глубина/interaction: все три adjustedCI включают0; изолированный эффект на качество не установлен, actual deep budgets различаются |
| Вариативность optimizer и mining | nc20_encoder_report_ru.md | Пять128update траекторий, четыре primaryCI включают0; описательная SD не доказывает стабильности полного обучения |
| Source-record negatives при difficulty matching | nc21_encoder_report_ru.md |1028fit queries/997groups; dense other−source−0,037227 с97,5%CI ниже0, hybridCI включает0; не чистая valid-time абляция |
| Base-anchor для transfer | nc22_encoder_report_ru.md | Известный KOdev anchor−reference+0,004536 с97,5%CI выше0; Company сохранение качества/NI и превосходство над zero-shot не установлены |
| Доступный native temporal reference | nc23_reference_report_ru.md |409queries/399groups: known auto−native base−0,041659,95%CI ниже0;818source parity checks; whole-paper replication и native-validity не заявляются |
| Современные temporal sources и dataset mapping | nc23_source_audit_ru.md | Q-TIE404, TempRetrieverempty, Nobel401 по провереннымURL; TDBench имеет projected labels, но license/mapping/split/evaluator gate остаётся |
| Исторические вопросы сохраняются после новой редакции | tests/test_temporal_validity.py, tests/test_kb.py | Контракты программной системы на тестовых сценариях |
| Нативная valid-time способность на опубликованных labels | TimeQA/TempReason/ChronoQA/ChunQiuTR/Adaptive Knowledge v6 audits | Не установлена; NC15 проверил144version links/1002train QA, но независимая document-validity семантика и evaluator ещё не подтверждены |
| Новизна относительно всей литературы | contribution_brief_ru.md / review chapter | Приоритет общих компонентов не установлен; три ближайшие работы добавлены по первоисточникам, выводы ограничены измеренными сравнениями |
| Установка без скрытых raw/model dependencies | nc14_fresh_install_report_ru.md / clean-clone export | Новый isolated venv,77tests/0skips и standalone wheel; тот же host/cache, не новая машина и не полный GPU setup |
| Повтор исследовательских расчётов в новом окружении | nc17_reproduction_report_ru.md / independent_replay_v1 | Новый clean clone/Python3.14venv без neural packages;592+408+409query results/source/gold replay проходят с предоставленными артефактами на том же host; neural inference не повторялся |

Интервалы, включающие ноль, не доказывают эквивалентности. Метки benchmark неполны;
отсутствие размеченного положительного не доказывает нерелевантность всех кандидатов.
Метрики разных checkpoints/pools/splits нельзя объединять в один лидерборд.

## Порядок воспроизведения

1. CPU-проверки: `uv run --frozen pytest -q`. Они не должны загружать модели/данные по сети.
2. При наличии локальных исходных артефактов:
   `uv run python experiments/finalize_nc9_after_runs.py --verify-nc9-only`.
   Для исторических frozen runs использовать checkout записанного source commit:
   даже изменение только service/src меняет общий digest. Данные/веса подключить извне.
3. NC13 resource recovery: `experiments/run_nc13_safe_external.py`, затем CPU replay
   `experiments/verify_nc13_external.py`. Использовать сохранённый source/input digest;
   исходные неудачные NC10/NC12 roots не перезапускать и не переписывать.
4. HTTP-замер уже завершён независимо от external: `experiments/run_nc13_api.py`,
   CPU replay `experiments/verify_nc13_api.py`, отчёт `experiments/report_nc13_runtime.py`.
   Шесть методов по100validation при concurrency1/2: всего1200requests, startup отдельно.
   После external controller `experiments/run_nc13_completion.py` запускает отдельную
   диагностику `experiments/run_nc13_truncation.py`, затем `--verify`, отчёт и commits/push.
   При external resource failure она допускается только после проверки completed domains
   и освобождения GPU; user cancellation блокирует продолжение. Автоповтора нет.
   Скрипты создают новые roots и отказываются перезаписывать существующие: читать
   status/logs до запуска; для повторной проверки использовать отдельный рабочий каталог
   с подключёнными сохранёнными локальными inputs, не удалять оригинальные артефакты.
5. Архивные команды обучения/финального теста в приложении Б справочные. Test447
   в текущем цикле не переоткрывать. Дообученные веса и raw данные не включены в Git;
   manifests/configs/лицензированные исходники нужны для полного восстановления.

Дополнительные зависимости NC10: `uv pip install -r configs/experiments/nc10_requirements.txt`.
Не менять окружение активной GPU-очереди. Наличие Git-репозитория само по себе не означает
наличие всех локальных данных/чекпоинтов; пропавшие inputs — явный blocker, не скрытая загрузка.

## Демонстрация защиты

Использовать docs/thesis/defense_demo_ru.md. Проверить readiness и доступные методы,
показать сравнение рангов и ссылки на источник чисел. В KB показать дату X до/после новой
редакции, отдельный unknown case и conservative review_required. Продемонстрировать
набор воспроизводимых программных контрактов; их нельзя представлять как независимый
исследовательский temporal benchmark. Доклад и заключение должны сохранять отрицательные
результаты роутинга и статус незавершённых экспериментов.

Критерии закрытия нативной временной применимости:
[data gate](../native_valid_time_acceptance.md). Его выполнение не заменяется успешным NC10.
