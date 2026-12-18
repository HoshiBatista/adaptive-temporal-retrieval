# NC15 — train-only защита от отрицательного переноса: диагностический пилот

Проверена одна заранее закреплённая политика без подбора по оценкам качества:
доля известных символьных триграмм запроса. Словарь построен на1675Company train
queries;383других train queries использованы для5%-квантиля. Related query groups
не пересекают fit/calibration. Порог0,9047619. Неизвестный запрос направляется в
исходный zero-shot hybrid, поддержанный — в tuned hybrid. Обучение и выбор пути
не используют gold, качество, corpus/domain ID или expensive-reranker результаты.

Контроли: always-zero, always-tuned, большинство символов выученного Unicode script
(HANGUL) и ожидаемое качество случайного выбора при той же доле tuned отдельно в
каждом evaluation domain. Script control — фиксированный простой baseline, не
выбранный победитель после sweep. Все решения сохранены в ignored artifacts до
чтения cache outcomes; исходный implementation commit `ab1972e`.

## Результаты

| Выборка | Queries | Always zero | Always tuned | Trigram fallback | Script control | Выбор tuned: trigram/script |
|---|---:|---:|---:|---:|---:|---:|
|Company validation|495|0,192729|0,345107|0,334898|0,344967|469/494|
|TEMPO history|801|0,207715|0,194567|0,207715|0,207715|0/0|
|TEMPO hsm|150|0,277994|0,272270|0,277994|0,277994|0/0|
|TEMPO politics|150|0,360634|0,326550|0,360634|0,360634|0/0|
|External pooled, descriptive|1101|0,238123|0,223135|0,238123|0,238123|0/0|

Метрика таблицы — nDCG@10. На Company fallback минус always-tuned:
−0,010209, exploratory95%group CI[−0,018057;−0,004143],3gains/18losses/474ties.
Fallback минус matched-fraction random expectation:
−0,002205,95%CI[−0,009537;+0,003765]; преимущество не установлено.
Company Recall100: tuned0,651852/fallback0,644781/script0,651852/zero0,439394.

На всех1101external queries обе политики выбирают zero-shot, поэтому воспроизводят
его результат точно. Разница fallback−tuned +0,014989 — отражение уже известного
отрицательного переноса NC13, не новое независимое подтверждение. При нулевой доле tuned
matched-fraction random также всегда выбирает zero; нулевая разница здесь следует
из идентичности решений, а не доказывает универсальную эквивалентность методов.
External Recall100 fallback/zero0,554996 против tuned0,526742.

## Интерпретация

Простой отказ от дообученного encoder вне его языковой поддержки предотвращает
наблюдавшееся ухудшение на этих внешних данных. Но trigram score дополнительно
отбрасывает полезные in-domain запросы и здесь хуже script baseline по среднему.
**Политика не внедряется в сервис и не объявляется улучшением основного метода.**
Пилот выявил failure mode самой защиты: высокая текстовая необычность не означает
вред дообучения. Нужна будущая проверка на смене домена при том же языке и новая
заранее закреплённая evaluation выборка. Причинно объяснять отрицательный перенос
только языком этот опыт не позволяет: меняются также домен, корпус и протокол.

Это retrospective development после наблюдения внешних outcomes, а не fresh
confirmatory research. Порог обучен без evaluation labels, однако выбор самой
гипотезы мотивирован уже увиденными результатами. Интервалы exploratory, без
заявления нового подтверждённого семейства гипотез или общей новизны.

Company кэш использует R2b checkpoint `c1e1…` и Kiwi; внешний — N1 checkpoint
`fcad…` и BM25S. Это применение одной политики к двум историческим конфигурациям,
не единый контролируемый cross-domain эксперимент. Общая Company+external метрика
не вычислялась. Нейронный inference и новая latency не измерялись; CPU нужен для
text guard, cached metric replay и bootstrap, GPU не ускорит отсутствующее обучение.
Онлайн-политика выбрала бы один encoder до retrieval, но память/загрузка/стоимость
переключения между моделями здесь не измерялись.

## Целостность и воспроизведение

External summary/trace hashes сопоставлены с NC13 verification; сохранённые zero и
tuned ranks заново оценены по исходным published gold:1101query coverage проверена.
Company summary hash сопоставлен с committed historical export,495per-query metrics
сверены по means и входным hash; original zero ranks в этом root отсутствуют,
поэтому полной rank→gold проверки Company здесь нет. Model/decisions/script/protocol
и входы закреплены hashes. Test447 records не декодировались.

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc15_fallback.py --verify
.venv/bin/pytest -q tests/test_nc15_support.py
```

Для нового воспроизведения из исходных inputs нужен отдельный checkout с тем же
source commit и отсутствующим `artifacts/nc15_fallback_v1`: сначала `--prepare`,
затем команда без флагов. Скрипт отказывается перезаписывать frozen pilot/export;
никаких скрытых downloads. [Результат](../experiments/results/nc15_fallback_v1.json),
[план и hashes](../experiments/results/nc15_fallback_plan_v1.json),
[протокол](nc15_bounded_protocol.md).
