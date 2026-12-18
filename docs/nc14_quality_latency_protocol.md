# NC14 — практическая стоимость, precision pilot и границы неухудшения

## A. Планирование на train-only development

Использовать только134NC9 router-score queries, входящие в официальный Company train,
не validation/test. Никакого нового fit или выбора политики: mean_full decisions
из NC9, full-data CE seed1729/step388 и фиксированный быстрый путь. Сравнить качество
этой политики с её полным CE-путём для планирования неопределённости.

Парный group bootstrap2000/1729; дополнительно cluster-influence стандартная ошибка.
Сетка допустимых потерь nDCG10 .0025/.005/.01/.02 является sensitivity grid,
не выбранным NI-допуском. Рассчитать нормальное приближение числа независимых групп
для одностороннего alpha.05/power.8 при нулевой истинной потере. Это оптимистичная
planning approximation по одному development распределению, не гарантированная мощность
на другом домене и не доказательство NI по уже виденным данным.

Ни финальный допуск, ни unseen dataset/split не выбраны. Confirmatory NI заблокирован
до независимого обоснования практической допустимой потери и наличия нетронутых
сопоставимых данных. Test447, Company validation и уже просмотренные transfer/outcomes
не становятся свежими из-за нового имени эксперимента. Для будущего единственного
primary policy-versus-full сравнения нужны lower quality bound > -epsilon и реальная
экономия стоимости; их нельзя заменять обычным интервалом, включающим0.

## B. Отдельный development HTTP-контроль на GPU

После terminal NC13 completion и проверки свободного GPU — один локальный сервер
с неизменными N1 weights/recipe/policy и теми же100NC13validation IDs. Повторно
использованные данные явно development, не подтверждение нового качества.

Три блока, concurrency1, три метода: global, adaptive и shuffled-route контроль.
В каждом блоке перемешать frozen adaptive route vector по seed1729+block, не меняя
числа deep calls. Маршруты фиксируются до inference без gold/CE outcomes. Контроль
реализуется выбором fast/global в клиентском harness; это finite-workload comparator,
не новый обученный или внедрённый онлайн-роутер. Клиентское время включает этот выбор.

Порядок методов Latin-square: adaptive/global/shuffled, global/shuffled/adaptive,
shuffled/adaptive/global. Порядок100queries одинаков для методов внутри блока,
меняется между блоками по seed. Три warmups перед каждой method workload, исключены
из метрик; всего900измеренных requests и27warmups. Startup отдельно, warm vector cache.
GPU startup cap600s, workload cap600s, один процесс inference, остановить потомков.

Проверять реальные CE counts: shuffled и adaptive должны совпадать в каждом блоке;
source/query/rank/gold hashes, повторяемость adaptive/global ranks между блоками,
published validation gold и nDCG/Recall replay. Латентность — p50/p95/throughput каждого
блока и диапазон между блоками; три повторения не считаются300independent quality queries.
Quality adaptive-minus-global CI считается по100queries/99groups один раз. Shuffled
качество описательное по каждому назначению; новых tests под удачные перестановки нет.

Non-inferiority и production SLO не заявляются; request peak VRAM не измеряется этой
программой. Не смешивать данные с FC/GFL1 или offline pair-cost. Протокол заранее
опубликован локальным коммитом; время удалённой публикации не выводится из Git dates.
