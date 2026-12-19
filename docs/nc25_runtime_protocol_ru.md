# NC25 — измерение стадии CE на GPU

Все три policy adaptive/binary/fixed25 из frozen NC25 сравниваются независимо
от offline качества.408query batch, два прохода, всего2448операций. Для каждого
query порядок циклически сдвигается, второй проход использует обратный порядок.
Все три варианта расходуют10200пар за проход. Один checkpoint на RTX5060Ti,
FP32/TF32off, concurrency1. Один warmup на100пар исключён из измерений.

Измеряется стадия CE с токенизацией, CUDA synchronization и fusion. Начальные
retrieval/routing/knapsack выполнены заранее и не включены. Запросы strip,
pair384longest_first/batch из frozen deployment. Это incremental stage timing.
Показатели не объявляются HTTP latency или полным online временем. Startup,
peak allocated/reserved и числа реальных пар сохраняются отдельно. Query тексты,
passages и logits остаются ignored. Gold labels не используются при сборе.

Все пути проверяются относительно предыдущего logit/rank trace. Погрешность
logits и точное совпадение ranks сохраняются. Несовпадение не скрывается.
Два прохода на тех же408запросах — повтор измерений, не816независимых наблюдений.
Резерв и новый обучающий sweep не используются. Автовозобновления нет.
