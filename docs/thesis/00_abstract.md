# Аннотация

*Числа FC включены по сохранённым сводкам; объём страниц уточняется после вёрстки.*

Выпускная квалификационная работа посвящена поиску фрагментов-свидетельств в базах
знаний, где одновременно хранятся несколько редакций одного документа. Цель работы —
повысить качество выбора нужной редакции и экспериментально обосновать, когда применять
дорогое переранжирование. Исследование проведено на открытом корейском бенчмарке
TimelyQABench / TimelyRAG. Протокол оценки включает групповое разбиение с аудитом пересечений, бутстреп-интервалы по группам запросов
и предварительную фиксацию основных сравнений. Ретроспективные анализы обозначены
отдельно; остаточные смысловые пересечения не исключены.

Серия базовых методов не дала установленного выигрыша над гибридным поиском. В неё вошли
готовые переранжировщики, временные эвристики и адаптивная маршрутизация, включая
однократную тестовую оценку. Декомпозиция ошибок объяснила причину: почти у половины
запросов правильного фрагмента нет среди 100 лучших кандидатов, а время вставки
документов не отражает применимость редакции. По её результатам предложен подход из
четырёх компонентов:

- лексический поиск с морфологическим анализом корейского языка;
- плотный энкодер, дообученный контрастивно с «версионными» трудными негативами
  (соседние редакции и тематически близкие фрагменты);
- списочно дообученный кросс-энкодер;
- маршрутизатор, который по признакам неоднозначности версий решает, запускать ли
  дорогое переранжирование.

Роутер исследуется как экспериментальный вариант, его положительный эффект не предполагается.
Глобальное смешивание оценок CE с быстрым рангом также включено в сравнения.

Дообучение энкодера почти удвоило nDCG@10 на валидационной выборке: 0,193 → 0,341, 95 %
доверительный интервал разности [0,127; 0,170]. Доля запросов без правильного фрагмента
среди 100 кандидатов снизилась с 42 % до 18 %. В одноэпохной абляции удаление соседних редакций снижает nDCG@10 плотного поиска
на 0,054; соответствующее ухудшение hybrid не установлено. Прирост значим во всех
шести типах вопросов и сильнее всего — на вопросах о нескольких версиях (+127 %). Без
дополнительного обучения он переносится на три неиспользованных домена бенчмарка
(+0,030…+0,064 nDCG@10, все интервалы с поправкой выше нуля). Аудит проверяет пересечения с данными разработки; общий синтетический механизм
генерации ограничивает независимость доменов.

Полное переранжирование кросс-энкодером ухудшает качество: 0,205 против 0,341. При этом
кросс-энкодер — лучший селектор версии внутри набора редакций. Ограничение его работы
семьями почти-дубликатов (VAR-CE) даёт малый, но систематический выигрыш: объединённо по
трём доменам +0,0022 [+0,0012; +0,0031], около 1 % относительно. Преимущество обучаемой маршрутизации
над случайной и простыми контролями в изученных постановках не установлено. На одной
RTX 5060 Ti медиана полного запроса составляет 92 мс для быстрого пути и 144 мс для VAR-CE.
В замороженном сравнении FC на 447 тестовых запросах nDCG@10 составил 0,1781 для
гибрида без дообучения, 0,3290 для быстрого пути, 0,3316 для VAR-CE и 0,3478 для
глобального слияния. F1: +0,1509 [+0,1239; +0,1796]; F2: +0,0026 [−0,0023; +0,0085];
F3: +0,0188 [+0,0019; +0,0346] (98,33 % интервалы с поправкой на три контраста).
Подтверждены дообучение против исходного гибрида и глобальное слияние против fast;
выигрыш VAR-CE не установлен. Прямое превосходство global над VAR не проверялось.
Тест ранее наблюдался в M4.26. В отдельном сопоставимом замере GFL1 p50/p95 глобального пути составили 313/474 мс (RTX 5060 Ti, concurrency1). Лексический поиск дополнительно
реализован на Rust с побитово идентичными оценками и ускорен в 145 раз (0,40 мс против 58 мс на запрос).

Дополнительный контроль NC9 разделил размер обучающей выборки и число обновлений:
при равных шагах преимущество большей выборки не установлено, а дополнительные шаги
полной модели помогают во всех трёх проверенных seed. Этот результат уточняет механизм
выигрыша, но не доказывает отдельного временного навыка. NC13 измерил 1200 HTTP-запросов
на 100 повторно используемых validation-вопросах при concurrency 1/2. Adaptive имеет
nDCG@10 0,374059, в среднем 58 CE-пар и p50/p95 259,70/431,81 мс при concurrency 1;
его преимущество над random expectation той же доли CE не установлено. Неухудшение
качества относительно полного пути не проверено. Это другой frozen deployment,
его числа не объединяются с историческим сравнением FC/GFL1.

Независимая оценка на 1101 запросе TEMPO установила ухудшение дообученного hybrid
относительно zero hybrid: Δ−0,014989,98,333%CI[−0,022520;−0,006604]. Преимущество
роутинга не установлено. Это ограничивает переносимость результатов исходного корпуса.

Работа содержит 6 глав и два приложения. Объём страниц и итоговое число иллюстраций,
таблиц и источников уточняются после окончательной сборки; черновые оценки не являются
фактом готовой вёрстки. Нативная valid-time способность на опубликованной подходящей
разметке остаётся непроверенной; программные as_of-контракты не заменяют этот эксперимент.

**Ключевые слова:** информационный поиск, поиск с учётом времени, версионированные
документы, плотный поиск, трудные негативы, кросс-энкодер, адаптивная маршрутизация,
генерация с дополнением поиском.

# Abstract

*FC numbers are integrated from committed summaries; pagination remains provisional.*

This thesis studies evidence retrieval in knowledge bases that hold several revisions of
the same document. The goal is to choose the applicable revision more reliably and to
justify, experimentally, when expensive reranking is worth its cost. Experiments use the
public Korean TimelyQABench / TimelyRAG benchmark. The evaluation protocol uses
audited grouped splits, query-group bootstrap intervals, and frozen protocols for the
main comparisons. Retrospective analyses are labelled; residual semantic overlap is not ruled out.

Off-the-shelf rerankers, temporal heuristics and adaptive routing over them (including a
one-shot test evaluation) gave no established gain over a hybrid retriever. An error
decomposition explains why: nearly half of the queries have no relevant passage among
the top 100 candidates, and document insertion time does not reflect applicability. The
proposed approach combines four components:

- morphology-aware Korean BM25;
- a dense encoder contrastively fine-tuned with version-aware hard negatives (sibling
  revisions and topically close passages);
- a listwise fine-tuned cross-encoder;
- a router that uses version-ambiguity features to decide when to invoke reranking.

The router is an experimental variant whose benefit must be tested. Global fusion of CE
scores with fast rank is also compared.

Encoder fine-tuning nearly doubles validation nDCG@10, from 0.193 to 0.341 (95% CI of the
difference [0.127, 0.170]). Removing sibling negatives costs 0.054 dense nDCG@10 in a one-epoch ablation;
the corresponding hybrid loss is not established. The gain holds for all six question types and is largest for
multiple-version questions (+127%). Without retraining, it transfers to three unused
benchmark domains (+0.030 to +0.064). Full cross-encoder reranking hurts (0.205), although
the cross-encoder selects revisions best. Restricting it to near-duplicate families
(VAR-CE) yields a small but systematic gain, pooled over the three domains +0.0022
[+0.0012, +0.0031]. Learned fast/deep routing superiority was not established in the studied
settings; equivalence to random was not tested. A bit-exact Rust BM25 is 145x faster than the Python reference (0.40 vs 58 ms).
The frozen FC comparison on 447 test queries yields nDCG@10 of 0.1781 for the
zero-shot hybrid, 0.3290 for fast, 0.3316 for VAR-CE and 0.3478 for global fusion.
F1: +0.1509 [+0.1239, +0.1796]; F2: +0.0026 [−0.0023, +0.0085];
F3: +0.0188 [+0.0019, +0.0346] (98.33% intervals, corrected for three contrasts).
Fine-tuning versus zero-shot hybrid and global fusion versus fast are confirmed; the VAR-CE gain is not established.
A direct global-versus-VAR superiority contrast was not tested. Test447 had earlier M4.26
exposure. A separate matched GFL1 sweep measures global-fusion p50/p95 at 313/474 ms (RTX 5060 Ti, concurrency1).

The NC9 equal-step control did not establish a training-size advantage; additional
updates of the full-data model helped for all three tested seeds. This conditional
development result does not isolate a temporal skill. NC13 measured 1,200 real HTTP
requests on 100 reused validation queries at concurrency 1/2. Adaptive routing achieved
nDCG@10 0.374059 with 58 CE pairs on average and concurrency-one p50/p95 of
259.70/431.81 ms. Its advantage over same-fraction random expectation was not established;
non-inferiority to the full path was not tested. This frozen deployment is separate
from FC/GFL1. Native document-valid-time retrieval on suitable published labels remains
unestablished; software as-of contracts provide a different kind of evidence.

An independent 1,101-query TEMPO evaluation found negative hybrid fine-tuning transfer:
delta −0.014989,98.333%CI[−0.022520;−0.006604]. Router superiority was not established.
The positive within-benchmark findings therefore do not imply general cross-corpus gains.

**Keywords:** information retrieval, temporal retrieval, versioned documents, dense
retrieval, hard negatives, cross-encoder, adaptive routing, retrieval-augmented generation.
