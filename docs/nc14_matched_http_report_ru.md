# NC14 — настоящий HTTP-контроль при одинаковом числе CE-вызовов

900измеренных requests и27warmups;100прежних validation queries/99groups.
Один RTX5060Ti, FP32/eager/TF32off, frozen N1 weights/Company-only policy.
Concurrency1, warm loopback, один сервер; порядок трёх методов чередуется.
Startup 39.68s отдельно при существующем corpus-vector cache.

| Block | Method | nDCG10 | Actual CE pairs | p50 ms | p95 ms | Requests/s |
|---|---|---:|---:|---:|---:|---:|
|0|adaptive|0.374059|5800|258.34|429.20|3.966|
|0|global_fused|0.379992|10000|326.24|466.33|2.958|
|0|shuffled|0.364157|5800|264.56|456.82|3.937|
|1|global_fused|0.379992|10000|329.70|465.52|2.940|
|1|shuffled|0.369241|5800|240.65|438.60|3.994|
|1|adaptive|0.374059|5800|261.49|432.62|3.966|
|2|shuffled|0.369536|5800|250.82|442.39|3.955|
|2|adaptive|0.374059|5800|262.64|430.13|3.969|
|2|global_fused|0.379992|10000|330.34|463.63|2.938|

Adaptive и shuffled выполнили ровно5800CE-пар в каждом блоке против10000у global.
Среднее время100requests: adaptive 25.207s,
shuffled 25.242s,
global 33.953s.
Это реальное исполнение с42%меньшим числом CE-пар, а не только offline cost proxy.

Adaptive-minus-global quality Δ-0.005933,95%group CI[-0.020737809252441935, 0.009167511853068678].
Gains/regressions/ties: [9, 16, 75].
Неухудшение не установлено: NI margin не выбран, обычный интервал не доказывает
эквивалентности. Это reused development, не свежая confirmatory оценка.

![Measured cost and quality](thesis/figures/nc14_matched_http.png)

Горизонтальные/вертикальные отрезки — min/max трёх блоков, не CI. Для shuffled
меняется assignment CE к запросам; повторные100queries не дают300quality samples.
Наблюдаемые средние shuffled ниже adaptive, но новый superiority test по трём
перестановкам не заявляется. Исходный NC13 adaptive-minus-random-expectation
интервал включает0; его вывод не заменён новым удобным сравнением.

## Проверка и границы

CPU replay проверил900traces, оригинальные published gold/validation IDs,
все квантили и CE counts, повторяемость adaptive/global ranks, групповой контраст.
Relevant source/helpers/plan совпадают с recorded clean commit67718fb; readiness
profiles подтверждают CUDA, FP32, TF32off и обе frozen model identities.
Shuffled — preassigned finite-workload контроль в клиенте, выбирающий настоящий
fast/global путь до HTTP-вызова; не новый обученный/внедрённый онлайн-роутер.
Его клиентское время учитывается; для его warmups вызывается global CE путь.
Запросы выполнялись без другой GPU-задачи. Параллельно правилась документация
и выполнялись небольшие CPU-проверки; startup отдельно, request peak VRAM
не измерен. Production SLO, cold/WAN/browser и равные миллисекунды не заявляются.

[Protocol](nc14_quality_latency_protocol.md),
[result](../experiments/results/nc14_matched_http_v1.json),
[CPU/source verification](../experiments/results/nc14_matched_http_verification_v1.json).
Rebuild: `uv run --frozen python experiments/report_nc14_matched_http.py`.
