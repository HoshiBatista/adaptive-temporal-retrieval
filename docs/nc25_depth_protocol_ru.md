# NC25 — адаптивная глубина при точном batch budget

Первый этап использует те же проверенные409fit/408score групп, признаки и сохранённые
CE logits, что NC24. Все данные ранее наблюдавшиеся Company official-train. Пулы,
энкодеры, CE weights и fusion остаются фиксированными. Доступны пути0/10/25/50/100.
Для каждого пути используются только logits соответствующего префикса, остальные
документы сохраняют прежний порядок. Полный путь обязан совпасть с original trace.

На409fit queries обучаются четыре Ridge(alpha1) для gains относительно fast,
с импутацией и scaling только на fit. Доступны только full pre-CE признаки.
На408score features вычисляются ожидаемые gains. Dynamic programming решает
multiple-choice knapsack, выделяя ровно25N CE-пар на batch, один путь на запрос.
Ties определяются порядком запросов и возрастающими глубинами. Цена считается
в CE-парах, реальная задержка этим не устанавливается.

Две основные разности adaptive−fixed25 и adaptive−binary0/100. Binary выбирает
ровноN/4запросов по predicted gain100, ties поID. Score408делится на4. Primary
family2, paired group bootstrap4000/1729,97,5%CI. Поддержка adaptive требует обеих
нижних границ выше0. Эксперимент проверяет batch allocation при среднем бюджете25.

Третий descriptive контроль выбираетN/4запросов равномерно случайно для100пар,
его математическое expected quality вычисляется как fast+.25*(full-fast).
Все allocations фиксируются и отдельно коммитятся до нового score-gold анализа.
Никакие realized logits, gains или labels не служат online allocation features.
Сохранённые logits используются для offline training targets и scoring.

Перед fitting фиксируются source/protocol. Проверка повторяет hashes/groups,
training fits/allocations, ranks/gold и CIs. Новые runtime/HTTP/GPU измерения
составляют следующий этап и не считаются выполненными этим cached analysis.
Независимый тест, практический NI margin и reserved cohort не открываются.
