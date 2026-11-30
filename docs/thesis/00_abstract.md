# Аннотация

*Черновик. Числа для этапов R3, R4, T1, итогового теста и E1 вставляются после
завершения соответствующих экспериментов; места помечены TBD.*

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
среди 100 кандидатов снизилась с 42 % до 18 %. Переранжирование: TBD. Маршрутизация: TBD.
Перенос без дообучения на три неиспользованных домена бенчмарка: TBD. Их независимость
от данных разработки подтверждена аудитом. Итоговая тестовая оценка: TBD. Лексический
поиск дополнительно реализован на Rust с побитово идентичными оценками. Ускорение: TBD.

Работа содержит 6 глав и приложение. Объём — TBD страниц, TBD таблиц, TBD рисунков,
31 источник.

**Ключевые слова:** информационный поиск, поиск с учётом времени, версионированные
документы, плотный поиск, трудные негативы, кросс-энкодер, адаптивная маршрутизация,
генерация с дополнением поиском.

# Abstract

*Draft. Results for R3, R4, T1, the final test and E1 are inserted once measured (TBD).*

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
difference [0.127, 0.170]). The share of queries without a relevant passage among 100
candidates drops from 42% to 18%. Reranking, routing, zero-shot transfer to three unused
benchmark domains, the final test and the speed-up of a bit-exact Rust implementation of
the lexical stage: TBD.

**Keywords:** information retrieval, temporal retrieval, versioned documents, dense
retrieval, hard negatives, cross-encoder, adaptive routing, retrieval-augmented generation.
