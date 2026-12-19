# NC17, пункт3 — precision pilot выбранного deployment

Использовать408outer-score IDs N1, входящих в official Company train и не
пересекающихся ни с1241fit IDs frozen E5/CE inner0, ни с409router-fit IDs.
Проверять целые query groups. Эти вопросы могли наблюдаться с другими моделями;
это обучающий development pilot, не новый подтверждающий тест.

Никакого fit/threshold selection. Использовать текущий FrozenPipeline N1 manifest
без изменений: encoder fcad,CE df6d,Ridge policy,unknown query insertion,
longest_first384,query128,head100,candidate300,RRF60,alpha.25,FP32/TF32off.
Запускать существующий SearchEngine с fast/global/adaptive одновременно; общий CE
оценивает100пар один раз на запрос. Это проверка качества/вариативности, **не**
измерение экономии времени: совместное выполнение методов разделяет CE cost.

Пул восстанавливается из verified corpus vectors и cached Kiwi top300; такие же
scores/tie IDs дают тот же lexical top300. Это offline cache adapter, не live BM25
latency. Реальные документы сохраняют исходные insertion metadata. QueryEncoder и
CE — настоящие CUDA модели. Все408rankings/route features/CE logits сохранить до
чтения408train gold; gold не загружать в DomainIndex,не передавать query_id.
Проверить router call counter до CE и replay fast→features→route→logits→fusion.

Посчитать paired quality delta adaptive−global и planning variance на groups с
existing NC14 planning formula. Допуски.0025/.005/.01/.02 — только sensitivity;
selected margin=null. Нормальное приближение с zero true loss оптимистично.
Модели/policy совпадают с deployment, но перенос variance с Company на будущий
Ko-StrategyQA cohort не подтверждён: одинаковая модель не делает populations
одинаковыми. Не заявлять NI или гарантированную мощность. Резерв2216queries не
открывать. GPU cap900s,одна попытка,без автоматического продолжения при отмене.
