# NC17 — повтор расчётов в отдельном окружении и обновлённые материалы защиты

## Изолированная CPU-проверка

В новый `git clone --no-hardlinks` на commit `6d72fec` установлен отдельный venv
с Python3.14.6 через frozen `uv.lock`; основное окружение использует Python3.13.11.
NumPy2.5.5, Pydantic2.14.4 и rank-bm25.2.2 загружены в новый venv. Проверены пути
импорта: пакет TemporalProof берётся из нового checkout, зависимости — из нового venv.
Torch, Transformers, sklearn и MLflow отсутствуют. Исходное дерево перед проверкой чистое.
Первоначальный offline bootstrap не нашёл cp314 NumPy в cache; последующий явный
сетевой bootstrap завершился успешно. Docker в этом WSL недоступен и не использовался.

Команды подготовки и проверки:

```bash
git clone --no-hardlinks /home/hoshibatista/adaptive-temporal-retrieval /tmp/temporalproof-nc17-replay-clone
git -C /tmp/temporalproof-nc17-replay-clone checkout 6d72fec
UV_PROJECT_ENVIRONMENT=/tmp/temporalproof-nc17-replay-venv uv sync \
  --project /tmp/temporalproof-nc17-replay-clone --frozen --no-default-groups --python 3.14
```

В clone подключены сохранённые `data/raw`, `models`, `artifacts` исходного хоста;
символические ссылки исключены локальным `.git/info/exclude`. Это предоставленные
исходные inputs, а не независимая повторная загрузка. Скрипты читают их, но права
read-only на уровне файловой системы не выставлялись. После подключения inputs:

```bash
cd /tmp/temporalproof-nc17-replay-clone
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /tmp/temporalproof-nc17-replay-venv/bin/python experiments/verify_nc17_replay.py \
  --output /tmp/temporalproof-nc17-replay-result.json
```

Успешно за8,45с воспроизведены paired transfer592queries, исправленный HTTP precision
pilot408queries и NC16candidate experiment409queries. Проверяются ранги/метрики,
исходные gold, source hashes и условие незакрытой confirmatory readiness; новое
обучение или neural inference не выполняется. Это независимое окружение на том же
хосте с предоставленными артефактами, не новая физическая машина и не полный GPU replay.
[Машиночитаемый результат](../experiments/results/nc17_independent_replay_v1.json).

## Черновики диплома и презентации

Новая сборка находится в `artifacts/thesis_nc17_v1`:

- `thesis.docx` и автономный `thesis.html`;
- `defense.pptx` и автономный `defense.html`,17слайдов.

Использован прежний проверяемый builder `experiments/build_nc16_thesis.py` без смены
toolchain; в главе результатов добавлены6.21/6.22, таблицы6.34/6.35 и рисунок6.10.
В библиографии62источника. Все четыре Pandoc stderr logs пусты. Проверка source/output
hashes и Office ZIP/XML прошла:2101DOCX paragraphs,47tables,10media files,17PPTX slides.
Это структурная проверка, а не число страниц или оценка офисной вёрстки.

```bash
.venv/bin/python experiments/build_nc16_thesis.py --verify --output artifacts/thesis_nc17_v1
```

[Build manifest](../experiments/results/nc17_thesis_build_v1.json) фиксирует все inputs
и outputs; Office-файлы остаются вне Git. Относительные ссылки на исследовательские
отчёты требуют исходного дерева репозитория. Приблизительно963слова доклада дают
7,41–8,75мин при110–130слов/мин без учёта пауз. Репетиция вслух не измерялась.
Вузовских требований пока нет: template, финальная пагинация, PDF и визуальная проверка
в Word/PowerPoint остаются открытыми. [Чек-лист репетиции](thesis/rehearsal_checklist_ru.md).

## Проверки кода и текста

Полный CPU suite:736passed,6опциональных integration skips,1существующее SQLAlchemy
warning. Thesis xrefs:64sections,46captioned tables,10figures,0problems. Все79ранее
зарегистрированных числовых утверждений проходят сверку; новые NC17значения
подтверждаются отдельными source/gold/rank replay, а не входят в старые79guards.
`ruff check .` и `ruff format --check .` проходят для559Pythonfiles.
API/UI и зависимости исследовательского проекта не менялись; web/build повторно
не запускались. Исходная проверка NC15archive снова проходит после восстановления
байтов по SHA-256. Это не означает восстановления всех старых временных каталогов.
