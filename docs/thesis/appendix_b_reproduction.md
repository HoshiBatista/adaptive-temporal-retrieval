# Приложение Б. Воспроизведение экспериментов

Все команды запускаются из корня репозитория. Каждый этап пишет в новый каталог
`artifacts/…` и отказывается перезаписывать существующий. Агрегированная сводка без
текстов бенчмарка хранится в `experiments/results/`, полный протокол — в отчёте `docs/`.
Пути к результатам предыдущих этапов (например, к чекпойнту R2b для R3) задаются в
конфигурации или флагами, приведёнными в отчёте.

## Б.1. Подготовка окружения и данных

```bash
uv sync --frozen --all-extras                 # зависимости по uv.lock (Rust-расширение — нужен rustc)
uv run --frozen temporalproof-audit --download                 # архив TimelyRAG по SHA-256
uv run --frozen temporalproof-prepare-split                    # групповое разбиение 2058/495/447
uv run --frozen temporalproof-fetch-encoder                    # multilingual-e5-small по SHA-256
uv run --frozen temporalproof-fetch-reranker                   # mMARCO MiniLM по SHA-256
uv run --frozen pytest -q                                      # быстрые CPU-тесты, без сети
```

Этапы с обучением и кросс-энкодером запускаются с дополнительными зависимостями
`--extra dense --extra routing --extra korean` (и `--extra tracking` для журнала MLflow).

## Б.2. Основные этапы

Общий вид команды: `uv run --frozen python -m temporalproof.evaluation.<модуль> --config
<конфигурация> --output-dir artifacts/<новый каталог>`.

Таблица Б.1 — Модули, конфигурации и результаты этапов

| Этап | Модуль | Конфигурация (`configs/experiments/`) | Сводка (`experiments/results/`) | Отчёт (`docs/`) |
|---|---|---|---|---|
| Аудит данных | `temporalproof.data.audit` | — | — | `dataset_card.md` |
| M1 BM25 | `temporalproof-bm25` (`baseline`) | `bm25_company_policies.json` | `bm25_company_policies_validation100_v1.json` | `m1_bm25_report.md` |
| M2 плотный и гибрид | `temporalproof-compare` (`comparison`) | `m2_company_policies.json` | `m2_company_policies_validation100_v1.json` | `m2_retrieval_report.md` |
| M3 готовые CE | `temporalproof-rerank` (`reranking`) | `m3_company_policies.json`, `m3_korean_company_policies.json` | `m3_*_validation100_v1.json` | `m3_reranker_report.md`, `m3_korean_reranker_report.md` |
| M4.26 правило по датам (тест) | `live_gate --final-test` | — | `m4_final_gate_test447_v1.json` | `m4_final_gate_test_report.md` |
| R1 декомпозиция ошибок | `error_decomposition` (`--output`, `--per-query`) | — | `r1_error_decomposition_v1.json` | `r1_error_decomposition_report.md` |
| R2a Kiwi-BM25 | `lexical_comparison` | — | `r2a_korean_bm25_v1.json` | `r2a_korean_bm25_report.md` |
| R2b дообучение E5 (Mac) | `dense_finetune` | `r2b_e5_finetune.json` | `r2b_e5_finetune_v1.json` | `r2b_e5_finetune_report.md` |
| R2b на эталонной GPU | `dense_finetune` | `cuda_20261201/r2b_e5_finetune.json` | `cuda_20261201/r2b_full.json` | `r2b_cuda_report.md` |
| Абляции A0–A4 | `dense_finetune`, затем `r2b_ablation --runs` | `cuda_20261201/r2b_ablation_a*.json` | `cuda_20261201/ablation_comparison.json` | `r2b_ablation_cuda_report.md` |
| R3 дообучение CE | `rerank_finetune` | `r3_cross_encoder.json`, `cuda_20261201/r3_cross_encoder.json` | `r3_cross_encoder_v1.json`, `cuda_20261201/r3_full.json` | `r3_cross_encoder_report.md`, `r3_cuda_report.md` |
| R4 маршрутизатор | `router_r4` | `r4_router.json`, `cuda_20261201/r4_router.json` | `r4_router_v1.json` | `r4_router_report.md` |
| VAR-CE | `var_ce` (`--partition`) | `var_ce_v2_frozen.json`, `cuda_20261201/var_ce_frozen.json` | `var_ce_validation_v2.json`, `cuda_followup_20261201/var_ce_company.json` | `var_ce_report.md`, `var_ce_cuda_validation_report.md` |
| Компоненты VAR и глобальное слияние | `var_components` (`--phase`) | `var_components_cuda_v1.json` | `var_components_cuda_v1/ablation.json` | `var_component_ablation_report.md` |
| T0 аудит переноса | `transfer_audit` (`--output`) | — | `t0_transfer_audit_v1.json` | `transfer_data_card.md` |
| T1 перенос | `transfer_t1` | `t1_transfer.json`, `cuda_20261201/t1_combined.json` | `cuda_followup_20261201/transfer.json` | `cuda_followup_transfer_report.md` |
| Процедурные зёрна | `dense_finetune`, `rerank_finetune`, `var_ce` | `cuda_20261201/seed1730_*.json`, `cuda_20261201/seed1731_*.json` | `cuda_followup_20261201/seed*.json` | `cuda_followup_seed_report.md` |
| N1 вложенная проверка роутера | `nested_router` (`--phase`) | `router_nested_cuda_v1.json` | `router_nested_cuda_v1/evaluation.json` | `router_nested_report.md` |
| Задержка полного запроса | `online_latency` | `cuda_20261201/t1_combined.json` | `cuda_followup_20261201/request_latency.json` | `cuda_followup_latency_report.md` |
| GFL1 глобальное слияние, задержка | `online_latency --include-global-fused`, `experiments/verify_global_latency.py` | `cuda_20261201/t1_combined.json` | `global_latency_v1.json` | `global_fusion_latency_protocol.md`, `global_fusion_latency_report.md` |
| E1 Rust BM25 | `rust_bm25_benchmark` (`--output`) | — | `e1_rust_bm25_v1.json` | `e1_rust_bm25_report.md` |
| VAR-M метаанализ | `var_meta` (`--output`) | — | `var_meta_v1.json` | `var_meta_report.md` |
| CAT срезы по типам | `category_slices` | — | `category_slices_mac_v1/*.json` | `category_slices_report.md` |
| FC-P мощность | `fc_power` (`--output`) | — | `fc_power_v1.json` | `fc_power_note.md` |
| ERR разбор ошибок на примерах | `experiments/error_examples.py` (`--output`) | — | `error_examples_v1.json` | раздел 6.14 |
| SVC сервис: совпадение и задержка | `experiments/service_benchmark.py` (`--output`) | — | `service_benchmark_v1.json` | `service.md` |
| FC итоговое сравнение | `experiments/run_final_cuda.sh` → `final_cuda` | `cuda_20261201/final_cuda_fc.json` | `final_cuda_v1/{test,validation,transfer_*}.json`, `verified_manifest.json`, `source_commit.txt` | `final_cuda_report.md`, `final_cuda_protocol.md`, `final_cuda_runbook_ru.md` |
| FC-E1 разбор исходов | `fc_error_analysis --output <новый JSON>` | `docs/fc_error_analysis_protocol.md` | `fc_error_analysis_v1.json` | `fc_error_analysis_report.md` |

Проверка CUDA-результатов, перенесённых в репозиторий, по контрольным суммам:
`uv run --frozen python experiments/verify_cuda_followup.py --output <новый файл>`.

## Б.3. Проверки текста работы

Таблица Б.2 — Автоматические проверки текста работы

| Проверка | Команда | Что проверяет |
|---|---|---|
| Числа в тексте | `uv run --frozen python -m temporalproof.evaluation.thesis_numbers` | 79 проверок числовых утверждений, включая NC13 API, совпадают с агрегатами в `experiments/results/` |
| Список литературы | `uv run --frozen python -m temporalproof.evaluation.thesis_refs` | каждый источник процитирован, нумерация — в порядке первого упоминания |
| Подписи и ссылки | `uv run --frozen python -m temporalproof.evaluation.thesis_xrefs` | подписи таблиц и рисунков пронумерованы по главам; ссылки на разделы, таблицы, рисунки и приложения существуют |
| Рисунки | `uv run --frozen python experiments/make_thesis_figures.py` | рисунки 6.1–6.6 строятся только из закоммиченных агрегатов |
| Текст FC | `uv run --frozen python -m temporalproof.evaluation.fc_fill --output <новый файл>` | таблица и формулировки раздела 6.6 из сводок FC, решения по замороженному правилу; редакционные оговорки уточнены после FC |
| Web/пакет/образы | `cd web && npm ci && npm run typecheck && npm test && npm run build`; `uv build --wheel`; `experiments/smoke_service_wheel.py --wheel <wheel>` | Node22, lockfile, HTTP/SQLite smoke собранного пакета вне checkout; контейнеры проверяет CI (см. `docs/service.md`) |

Первые три проверки входят в обычный набор тестов (`pytest`), поэтому расхождение текста
и данных обнаруживается при каждом прогоне тестов.

## Б.4. Дополнительный цикл NC13

Все команды ниже требуют сохранённых локальных inputs/моделей; скрытых downloads
нет. Скрипты измерений/проверок создают отдельные roots и не перезаписывают прежние
результаты. До повторного исполнения прочитать status/logs и использовать отдельный
checkout/рабочий каталог с сохранёнными артефактами. Не удалять исходные evidence roots.

Таблица Б.3 — Измерения и воспроизведение дополнительного цикла NC13

| Этап | Команда после `uv run --frozen python` | Что проверено / условие |
|---|---|---|
| Полный HTTP workload | `experiments/run_nc13_api.py` | Всего1200requests, validation100, c1/c2; уже выполнен |
| Независимый HTTP replay | `experiments/verify_nc13_api.py` | Hashes, gold IDs, source commit, traces, grouped contrast; уже выполнен |
| Таблица/график HTTP | `experiments/report_nc13_runtime.py` | Строятся из verified export, без нового inference |
| Фактический data audit | `experiments/audit_nc13_temporal_data.py --verify` | Локальные byte hashes/schema100records; без сети |
| Resource-only continuation | `experiments/run_nc13_safe_external.py` | Проверенные caches; исходные batch/weights/precision; не запускать дубликат |
| Проверка external | `experiments/verify_nc13_external.py` | Completed domains и, только при finished, pooled family |
| Длинные запросы | `experiments/run_nc13_truncation.py`, затем `--verify` | Замороженные32IDs/пулы; GPU cap600s, CPU replay; отдельно от transfer |
| Очередь завершения | `experiments/run_nc13_completion.py` | Ждёт terminal external; cancellation blocks, resource failure сохраняется; guarded commits/push |

Подробные [протокол NC13](../nc13_protocol.md), [completion protocol](../nc13_completion_protocol.md)
и [контроль ресурсов](../nc13_allocator_report_ru.md). CUDA-профили и HTTP используют
разные workloads; перенос peak VRAM или p95 между ними не допускается.
