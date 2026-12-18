# Карта утверждений и доказательств

| Утверждение | Источник | Область вывода / ограничение |
|---|---|---|
| Дообучение E5 и глобальное слияние улучшают основной поиск | FC / final_cuda_report.md | TimelyQABench, test447 с исторической экспозицией M4.26 |
| Есть перенос на другие домены | cuda_followup_transfer_report.md | Три домена того же синтетического источника, не независимый реальный benchmark |
| Больше шагов полной модели помогают | nc9_completed_results.md | Три seed, фиксированный E5, ранее наблюдавшиеся409queries/399groups |
| Эффект размера при равных шагах | nc9_completed_results.md | Преимущество не установлено; отсутствие эффекта не доказано |
| Обучаемый роутер превосходит простые контроли в development | NC7/NC9/NC10 router diagnostic | Не установлено; усреднение целей, семантические признаки и штраф за вред не дали подтверждения |
| Внешний роутер против random expectation той же доли CE | NC13r external, P3 | Pooled контраст пока не получен; resource-only continuation активен, не сравнение при равных миллисекундах |
| Новый независимый перенос | NC13r external | History801 проверен в NC12; новый recovery run активен. BM25S/longest_first вариант; pooled интервалы ещё не получены |
| Задержка HTTP-запроса | nc13_gpu_and_api_report.md / nc13_api_verification_v1.json | Измерено1200HTTP requests:6методов ×100validation ×c1/c2; warm loopback, фиксированный порядок, startup отдельно |
| Обучаемый роутер помогает в live HTTP | NC13 API, первичный grouped contrast | Δ+0,005080 CI[−0,007242;+0,017788] против same-rate random expectation; преимущество и non-inferiority не установлены |
| Исторические вопросы сохраняются после новой редакции | tests/test_temporal_validity.py, tests/test_kb.py | Контракты программной системы на тестовых сценариях |
| Нативная valid-time способность на опубликованных labels | NC9 TimeQA / NC13 TempReason и ChronoQA audit / temporal contracts | Не установлена. Проверено100реальных записей; интервалы фактов и QA gold не заменяют document-validity chains/qrels; data gate открыт |
| Новизна относительно всей литературы | nc0_related_work_ru.md | Не установлена для общих компонентов. Выводы ограничены измеренными сравнениями |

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
