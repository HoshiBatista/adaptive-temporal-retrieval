# NC23 — доступный native temporal reference на новом encoder pilot

Автоматический путь reviewed TimelyRAG source5213a0c выполнен на новом fixed128update E5reference и409official-train score queries/399groups. Corpus30000,Kiwi+E5RRF60top300scorevector,затем native NumPy reverse argsort/top100. Это согласованный code-path control,не whole-paper score replication;source/dependencies/backbone/split и metric limits раскрыты.

| Variant | Full-qrel nDCG10 |
|---|---:|
|base|0.308215|
|known|0.266557|
|unknown|0.280622|

Primary known-auto−native-base Δ-0.041659,95%group CI[-0.057922;-0.025988],2000draws/1729. Gains/losses/ties60/115/234. Интервал ниже0:выбранный неизменный automatic kernel ухудшает качество при этих условиях. Unknown-insertion case описательный,без отдельного primary superiority claim.

Это не доказывает вред любого temporal retrieval или причину каждой регрессии. Измеряется insertion-proxy heuristic без document-valid-time gold. Candidate top100set сохраняется,unknown не объявляется valid/invalid.

818adapter/original auto top10parity cases проходят:409queries×known/unknown. Original evaluate_2stage останавливается на первом metric boundary,с sentinel[-1] лишь для входа в callback. Реальные qrels при inference не передаются;вызов oracle grid запрещён guard. Sentinel не является benchmark label и никогда не оценивается. Проверены2unitguards,3synthetic integration cases и полная real-query parity.

Base здесь использует native reverse-NumPy ties. Его0,308215нельзя напрямую трактовать как регрессию прежнего ID-ascending RRF0,309585:это другой tie protocol. Primary auto/base pairs используют одинаковый новый pool/order. Canonical full-qrel nDCG10 не подменяется upstream-prefix normalization или статьёй с другими backbones.

CPU replay повторяет source/hash checks,embedding→RRF→native rankings,оригинальный code path до oracle,source qrels и paired group CI. Нового neural inference или latency benchmark нет. Service/core/weights не заменяются.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python experiments/run_nc23_reference.py verify
```

[Протокол](nc23_reference_protocol.md), [results](../experiments/results/nc23_reference_v1.json), [source audit/blockers](nc23_source_audit_ru.md).

Q-TIE full replication по проверенному URL блокируется404;TempRetriever repository пуст;Nobel mirror endpoint401. TDBench имеет projected correct/incorrect rows,но требует отдельного mapping/rights/evaluator protocol для evidence retrieval. Их недоступные или несовпадающие части не засчитаны воспроизведёнными.
