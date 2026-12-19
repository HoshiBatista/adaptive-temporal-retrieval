# NC16 — продолжение пунктов3–5

## Пункт3: candidate budget, train-only development

Один заранее фиксированный intervention без sweep: sparse/dense balance при
одинаковых100candidate documents. Это развитие ранее выполненных M4.8–M4.10
zero-shot depth/character-union опытов, не их повтор и не заявление новизны.
Модели — frozen N1-inner0 tuned E5/CE;409score queries находятся в official Company
train и не входят в1241model fit queries; проверять целые query groups. Их исходы
ранее использовались в development, поэтому новая оценка не fresh/confirmatory.
Ни Company validation, ни test447, ни exposed external gold не открывать.

Общий корпус30000passages, lexical Kiwi top300 из verified N1 cache; tuned dense
top300 с теми же весами. Cached corpus vectors закрепить hash, corpus digest/order,
float32 shape/norms;64passages по hash IDs заново закодировать на GPU, допустимый
max abs discrepancy1e-5. Пробу выбрать без outcomes. Все409query vectors посчитать
на GPU, query128/passages512,batch64,seed1729,FP32/TF32off. Веса не обучать.

Контроль: RRF offset60, выход100. Intervention: сохранить первые10control results,
затем выбирать уникальные документы поочерёдно из sparse/dense top300, пока размер
не станет100; оставшиеся90упорядочить по исходному RRF score/ID. Отсутствие нового
fast nDCG10 эффекта ожидается по конструкции; цель — Recall100 и downstream CE.
Sparse100/dense100 — описательные контроли. Зафиксировать все pools до gold.

Одинаковый frozen CE оценивает100пар каждого arm независимо; порядок двух arms
чередуется по query position. Batch64, max_pair384, явно longest_first adapter,
fusion alpha.25 через существующий selective_fusion. Реальные81800CE pairs при
полном выполнении409queries; без совместного использования logits в подсчёте
работы. CE operation times — описательные, не live HTTP/p95 или production SLO.
E5 и CE не держать одновременно на GPU. Лимит всего GPU job1200s, отмена сохраняет
traces, не допускает автоматического повтора/публикации неполного результата.

После всех ranks открыть только409train qrels. Primary family2:
1. balanced-minus-RRF Recall100 доCE;
2. balanced-minus-RRF nDCG10 после global fusion.
Paired group bootstrap2000/1729,97.5%intervals (Bonferroni family2),95% дополнительно
для описания. Отчёт включает регрессии, rescued/lost-all published positives,
exact overlap с историческим N1 pool, новые measured resource/timing scopes.
Qrels неполны; unjudged≠irrelevant. Не выбирать квоты/порог по итогам.
При fail/time cap — terminal failure с сохранением частичных фактов, без выигрыша.

## Пункт4: условия будущего confirmatory эксперимента

Сделать machine-readable readiness gate и протокол. До новой confirmatory оценки
нужны обоснованный practical NI margin, frozen deployment/primary comparator,
сопоставимый train-only precision pilot и fresh group-audited cohort, не включающий
уже наблюдавшиеся Company validation/test/transfer/TEMPO outcomes. Из NC14 нельзя
автоматически перенести planning variance другого CE/policy. До выполнения gate
не запускать test и не выбирать удобный margin по видимому интервалу. Record
blocked reasons вместо фиктивного закрытия. Обычный CI, включающий0, не доказывает NI.

## Пункт5: сборка и демонстрация

Обновить stale defense demo под историческую/frozen N1 конфигурации и фактические
NC13/14/15 ограничения, явно отделить software contract от native data proof.
Добавить воспроизводимую сборку текста с явным порядком глав и standalone slide
artifact; исходники и build manifest, без личных документов/данных/моделей в Git.
Университетский template/финальную пагинацию не выдумывать. Сборка черновика не
означает соответствие всем требованиям вуза. После milestones — отдельные commits.
