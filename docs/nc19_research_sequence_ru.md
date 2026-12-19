# Последовательность исследований после NC18

Пользователь подтвердил все пять направлений по порядку. Новые серии являются
контролируемыми development studies: Company train и уже исследованный Ko-StrategyQA
dev не объявляются нетронутыми тестами. Резерв 2216 queries не расходуется.
Каждый важный этап фиксируется отдельным commit; отрицательные результаты сохраняются.

1. **NC19: факторный контракт роутера.** Четыре варианта train features:
   known/unknown query insertion × depth100/300. Один и тот же matched-service target,
   Ridge, group folds и OOF threshold; score всегда unknown/top300. Основные контрасты:
   средний эффект обработки даты, глубины и их interaction. Только effect данной
   процедуры на фиксированном development split, не универсальная причинность.
2. **NC20: источники вариативности энкодера.** Фиксировать query-positive support,
   batch order, число обновлений, последнее состояние и отсутствие epoch selection.
   Референс + два optimization seeds при неизменных mined negatives; отдельно два
   mining seeds при фиксированном optimization seed. Это однофакторные perturbations,
   не оценка генеральной дисперсии по трём зависимым наблюдениям.
3. **NC21: сложность и происхождение негативов.** Только общие training examples,
   одинаковые optimizer steps и число negatives; source-record slots против non-record
   negatives, подобранных по fixed base-encoder cosine/length. Аудит matching до fit.
   Record membership не доказывает temporal validity, отсутствие qrel не означает
   истинную нерелевантность. При недостаточном overlap/balance — явный blocker.
4. **NC22: регуляризация к исходному энкодеру.** Один фиксированный anchor objective
   против того же unregularized reference, без HPO по внешним outcomes. Teacher vectors
   получены от исходного encoder, gold score queries в anchor не участвует. Company
   и уже наблюдавшийся KO dev дают development evidence, не fresh confirmation.
5. **NC23: ближайшие временные методы.** Аудит первичных TempRetriever/Q-TIE code,
   доступности, лицензий, schema/splits/evaluator и пригодности локального baseline.
   Выполнить один сопоставимый доступный reference path; несовпадения и blockers
   не подменять цифрами из статьи или заявлением полной репликации.

Для NC20–22 сначала ограниченный GPU resource smoke без выбора по качеству, затем
фиксированный короткий update budget, отдельные new roots, FP32/TF32off, последний
checkpoint, отсутствие скрытых downloads. До новых outcomes фиксируются configs,
источники, контрасты, correction families и stop rules. Нормальные unit tests — CPU,
без raw/weights/network. Core frozen source и старые артефакты не переписываются.
