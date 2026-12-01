# Инструкция: что запустить на CUDA-машине

Всё ниже выполняется на машине с RTX 5060 Ti, где лежат CUDA-артефакты
(`artifacts/cuda_20261201/...`). Общее время — **меньше часа**. Шаги выполняются строго по
порядку, и запускать нужно по одному заданию.

## 0. Подготовка (1 мин)

```bash
cd adaptive-temporal-retrieval
git pull --ff-only origin main
uv sync --frozen --all-extras
uv run --frozen pytest -q            # должно быть: все тесты зелёные
nvidia-smi                           # GPU свободен, других задач нет
ls artifacts/cuda_20261201/r2b_full_v1/summary.json artifacts/cuda_20261201/r3_full_v1/summary.json
```

## 1. Срезы по категориям для уже готовых результатов (CPU, ~1 мин, без GPU)

Новых моделей здесь нет: скрипт читает построчные результаты прошлых CUDA-прогонов.

```bash
mkdir -p artifacts/cat_cuda
for d in university terms_of_service law; do
  uv run --frozen python -m temporalproof.evaluation.category_slices --domain $d \
    --per-query artifacts/cuda_20261201/t1_combined_v1/${d}_per_query.jsonl \
    --candidate e5_ft_hybrid --control e5_zero_shot_hybrid \
    --output artifacts/cat_cuda/transfer_${d}_ft.json
  uv run --frozen python -m temporalproof.evaluation.category_slices --domain $d \
    --per-query artifacts/cuda_20261201/t1_combined_v1/${d}_per_query.jsonl \
    --candidate var_ce --control e5_ft_hybrid \
    --output artifacts/cat_cuda/transfer_${d}_var.json
done
uv run --frozen python -m temporalproof.evaluation.category_slices --domain company_policies \
  --per-query artifacts/cuda_20261201/var_ce_validation_v1/per_query.jsonl \
  --candidate var_ce_a0.25 --control fast \
  --output artifacts/cat_cuda/validation_var.json
```

Если у какого-то файла другое имя, найдите его так:
`ls artifacts/cuda_20261201/t1_combined_v1/ artifacts/cuda_20261201/var_ce_validation_v1/`.
Затем скопируйте JSON в репозиторий (в них только агрегаты, без текстов):

```bash
mkdir -p experiments/results/category_slices_cuda_v1
cp artifacts/cat_cuda/*.json experiments/results/category_slices_cuda_v1/
```

## 2. Smoke финального сравнения на GPU (~2 мин, только validation, тест не трогается)

```bash
uv run --frozen python -m temporalproof.evaluation.final_cuda \
  --config configs/experiments/cuda_20261201/final_cuda_fc.json \
  --job validation --output-dir artifacts/cuda_20261201/fc_smoke_gpu --smoke --device cuda \
  --smoke-r2b artifacts/cuda_20261201/r2b_full_v1 --smoke-r3 artifacts/cuda_20261201/r3_full_v1
```

Ожидается строка `all rankings saved before reading qrels`, а затем дельты. Это проверка,
что всё работает на CUDA с настоящими чекпойнтами (20 запросов validation). Цифры smoke
**не** результат.

## 3. Финальное сравнение FC (~45 мин)

Протокол `docs/final_cuda_protocol.md` уже запушен. Скрипт сам проверит, что дерево
чистое и HEAD совпадает с `origin/main`. Тест запускается **один раз**, последним.

```bash
bash experiments/run_final_cuda.sh
tail -f artifacts/cuda_20261201/final_cuda_v1/queue.log     # прогресс
```

Порядок: University → ToS → Law → validation → **test447**. При ошибке любого шага скрипт
остановится до теста. В этом случае **ничего не удаляйте и не перезапускайте** — сообщите
мне содержимое `artifacts/cuda_20261201/final_cuda_v1/*.stdout`.

## 4. Сохранить агрегаты в репозиторий

```bash
mkdir -p experiments/results/final_cuda_v1
for j in transfer_university transfer_terms_of_service transfer_law validation test; do
  cp artifacts/cuda_20261201/final_cuda_v1/$j/summary.json experiments/results/final_cuda_v1/$j.json
done
cp artifacts/cuda_20261201/final_cuda_v1/source_commit.txt experiments/results/final_cuda_v1/
git add experiments/results/category_slices_cuda_v1 experiments/results/final_cuda_v1
git commit -m "Record FC final comparison and CUDA category slices"
git push origin main
```

В `summary.json` нет текстов бенчмарка, только метрики, хеши и интервалы. Файлы
`predictions.jsonl` и `per_query.jsonl` остаются в `artifacts/` и в git не попадают.

После пуша я подтяну результаты и впишу их в отчёты и в главы 6 и 8 диплома. Текст
генерируется скриптом с формулировками, зафиксированными до запуска (на Mac, без GPU):

```bash
uv run --frozen python -m temporalproof.evaluation.fc_fill --output artifacts/fc_fill/fill.md
```

Скрипт откажется работать, если какой-то прогон пробный, конфигурация отличается от
замороженной, в тесте не 447 запросов / 435 групп или протокол изменился после запуска.
