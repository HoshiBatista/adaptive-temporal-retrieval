# NC14 — новая установка и исправление зависимости тестов API

Проверка выполнена в новом изолированном venv Python3.13.11, на той же машине.
Финальный минимальный профиль установлен из неизменяемого lock через wheel cache;
это новая установка зависимостей, но не новая машина и не доказательство чистого
GPU-окружения. Системные site-packages отключены. Torch/Transformers/MLflow/sklearn
отсутствуют; обязательные зависимости действительно импортируются из нового venv.

## Найденный дефект и исправление

При первой установке `service`+default dev тесты API не собирались:
Starlette TestClient требовал HTTP-клиент, а старое исследовательское окружение
получало его транзитивно. В dev явно добавлен `httpx2>=2.18,<3`, lock закрепляет
2.18.1. Production service dependency не расширена. Это зависимость тестового
клиента; данные/модели не загружались. [Package metadata](https://pypi.org/project/httpx2/).

Новый минимальный CI job устанавливает только service+dev и запускает тот же набор
контрактов и standalone-wheel smoke. GitHub Actions для нового commit пока не
выполнялся локально; проверены команды, не remote CI success.

## Фактически выполнено

- Финальный venv:30packages, `uv sync --frozen --extra service --offline`.
  Cache был наполнен ранней явной установкой небольших CPU/service зависимостей.
- 77CPU tests: API/engine/routing/KB/temporal/metrics/BM25 и числовые/структурные
  проверки диплома.77passed,0skipped,0errors/failures.
- Standalone-wheel smoke под `python -I`, в новом пустом каталоге: health/OpenAPI,
  migrations, две редакции и historical search, conservative review_required,
  input errors. Импорт из wheel, без моделей и benchmark inputs.
- Отдельный более широкий CPU-profile с routing/Rust также собран;57целевых
  service/temporal/Rust проверок прошли. Это отдельный профиль, не полный GPU-suite.
- Полный suite нового worktree в существующем research environment:
  719passed,6optional skips,2existing warnings. Он не называется проверкой нового venv.
- Ruff check/format проходят. Числовой guard расширен с69до79положений: все79
  совпадают с committed aggregates; английская NC13-аннотация проверяется отдельно.

## Повторение

В отдельном чистом checkout и ещё не существующем окружении:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/temporalproof-service-check uv sync --frozen --extra service
UV_PROJECT_ENVIRONMENT=/tmp/temporalproof-service-check uv build --wheel --out-dir artifacts/clean-wheel/dist
/tmp/temporalproof-service-check/bin/python experiments/verify_nc14_fresh_install.py \
  --wheel artifacts/clean-wheel/dist/temporalproof-0.1.0-py3-none-any.whl
```

Указывать `--offline` при установке только при наличии всех cached dependencies;
первоначальная offline попытка здесь закономерно не нашла pydantic-core в cache.
Проверяющий скрипт создаёт новый root и отказывается затереть существующий export.
Обучение, получение моделей и full GPU setup остаются отдельными явными командами.

[Machine-readable evidence](../experiments/results/nc14_fresh_install_v1.json) содержит
точные версии, hashes lock/pyproject/wheel/logs, исходный commit и JUnit counts.
Root измерений `artifacts/nc14_fresh_verification_v1`; raw logs/site-packages в Git не входят.

## Проверка именно чистого clone

Дополнительно создан отдельный локальный clone с `--no-hardlinks`, без переноса
ignored директорий из рабочего репозитория. В нём отсутствуют `data/raw` и `models`;
создан ещё один пустой venv и установлен только service+dev из frozen cache. Заново
собран wheel;77tests/0skips и standalone-wheel smoke прошли. Git dirty=false перед
созданием export. Это подтверждает отсутствие скрытой зависимости этих контрактов
от старых raw/model файлов и исходного site-packages, но остаётся той же машиной.

[Clean-clone evidence](../experiments/results/nc14_clean_clone_v1.json) записывает
source commit, отсутствие raw/model dirs, package versions и hashes новых logs/wheel.
Скрипт поддерживает `--root`/`--output`, чтобы повторная проверка не затирала первую.
