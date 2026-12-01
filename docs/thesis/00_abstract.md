# Аннотация

*Черновик. Не хватает результатов итогового сравнения FC на test447 (помечены TBD).*

Выпускная квалификационная работа посвящена поиску фрагментов-свидетельств в базах
знаний, где одновременно хранятся несколько редакций одного документа. Цель работы —
повысить качество выбора нужной редакции и экспериментально обосновать, когда применять
дорогое переранжирование. Исследование проведено на открытом корейском бенчмарке
TimelyQABench / TimelyRAG. Протокол оценки включает групповое разбиение без утечки
данных, бутстреп-интервалы по группам запросов и публикацию протокола каждого
эксперимента до получения его результатов.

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

Дообучение энкодера почти удвоило nDCG@10 на валидационной выборке: 0,193 → 0,341, 95 %
доверительный интервал разности [0,127; 0,170]. Доля запросов без правильного фрагмента
среди 100 кандидатов снизилась с 42 % до 18 %. Абляции показали, что ключевой ингредиент —
соседние редакции как негативы: без них качество падает на 0,054. Прирост значим во всех
шести типах вопросов и сильнее всего — на вопросах о нескольких версиях (+127 %). Без
дополнительного обучения он переносится на три неиспользованных домена бенчмарка
(+0,030…+0,064 nDCG@10, все интервалы с поправкой выше нуля). Независимость доменов от
данных разработки подтверждена аудитом.

Полное переранжирование кросс-энкодером ухудшает качество: 0,205 против 0,341. При этом
кросс-энкодер — лучший селектор версии внутри набора редакций. Ограничение его работы
семьями почти-дубликатов (VAR-CE) даёт малый, но систематический выигрыш: объединённо по
трём доменам +0,0022 [+0,0012; +0,0031], около 1 % относительно. Обучаемая маршрутизация
между быстрым и дорогим путём в трёх постановках не превзошла случайную. На одной
RTX 5060 Ti медиана полного запроса составляет 92 мс для быстрого пути и 144 мс для VAR-CE.
Итоговое сравнение на отложенной тестовой выборке: TBD. Лексический поиск дополнительно
реализован на Rust с побитово идентичными оценками и ускорен в 145 раз (0,40 мс против 58 мс на запрос).

Работа содержит 6 глав и два приложения: около 50 страниц основного текста (уточняется после
вёрстки по ГОСТ), 31 таблица, 6 рисунков, 57 источников.

**Ключевые слова:** информационный поиск, поиск с учётом времени, версионированные
документы, плотный поиск, трудные негативы, кросс-энкодер, адаптивная маршрутизация,
генерация с дополнением поиском.

# Abstract

*Draft. The final frozen comparison (FC, test447) is still TBD.*

This thesis studies evidence retrieval in knowledge bases that hold several revisions of
the same document. The goal is to choose the applicable revision more reliably and to
justify, experimentally, when expensive reranking is worth its cost. Experiments use the
public Korean TimelyQABench / TimelyRAG benchmark. The evaluation protocol uses
leakage-free grouped splits, query-group bootstrap intervals, and protocols published
before results are computed.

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

Encoder fine-tuning nearly doubles validation nDCG@10, from 0.193 to 0.341 (95% CI of the
difference [0.127, 0.170]). Sibling-revision negatives are the key ingredient: removing
them costs 0.054. The gain holds for all six question types and is largest for
multiple-version questions (+127%). Without retraining, it transfers to three unused
benchmark domains (+0.030 to +0.064). Full cross-encoder reranking hurts (0.205), although
the cross-encoder selects revisions best. Restricting it to near-duplicate families
(VAR-CE) yields a small but systematic gain, pooled over the three domains +0.0022
[+0.0012, +0.0031]. Learned fast/deep routing did not beat random routing in three
settings. A bit-exact Rust BM25 is 145x faster than the Python reference (0.40 vs 58 ms).
The final frozen test comparison remains TBD.

**Keywords:** information retrieval, temporal retrieval, versioned documents, dense
retrieval, hard negatives, cross-encoder, adaptive routing, retrieval-augmented generation.
