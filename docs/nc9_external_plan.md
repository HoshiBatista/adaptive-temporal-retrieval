# NC9-D — concrete external-data preparation plan

Pinned release: TEMPO `1dba7027d0afa628993c6dd794e9b68c657a6fac`.
[Nine files, byte limits, SHA256 and URLs](../configs/datasets/nc9_tempo_sources_v1.json).
Domain choice based on previously recorded metadata/sample-size needs, not retrieval scores.

| Domain | Queries (metadata) | Compressed corpus bytes |
|---|---:|---:|
|history|801|641160431|
|hsm|150|300549798|
|politics|150|238570967|

Including examples and steps:1190718300bytes (~1.19GB decimal). Local free disk checked:
623GiB available before download. Further indexes/embeddings require their own measured
resource plan; this approval does not start unspecified GPU inference.

Dataset card declares CC-BY-4.0 and notes underlying StackExchange CC-BY-SA. Attribute
TEMPO/tempo26 and underlying StackExchange sources; raw text/files are not redistributed.
Code license is separately unresolved: upstream code will not be executed or copied.
The dataset card does not settle every underlying document's rights.

Roles fixed before content access: these domains are candidate confirmation sets;
structural and overlap audits may read rows, but must not run a ranker or tune methods
using gold outcomes. Log access and retain all failures. Iota/Law and Company are prior
development/comparison sources. Final independence is not asserted until overlap/group
audit; matched/near-duplicate query families must not cross development/final roles.

After authorized download:

1. Verify nine byte counts/SHA256; never overwrite mismatching originals.
2. Audit actual rows/schema, qrel resolution/cardinality and step-parent mapping;
   inspect bounded samples as untrusted data, export counts/hashes only.
3. Audit exact/near query overlap against Company/Iota/Law and across domains. Audit
   shared positive evidence/version families; define conservative groups before metrics.
   Reuse existing grouping policy: NFKC/casefold whitespace normalization, digit-masked
   templates, character-trigram Jaccard>=.90 and shared normalized passage hashes.
   Company associated passages and TEMPO positive evidence participate. Also include
   the40TimeQA audit articles' questions as prior exposure. Exclude entire components
   touching these prior-development sources; retain external-only components as groups.
   This is a conservative structural audit, not a proof of semantic independence.
4. Record temporal schema and ambiguity without manufacturing event/valid intervals.
5. Freeze methods/weights and contrast family using Company development only. Include
   zero-shot vs tuned encoder, matched candidates, fixed reranking and simple controls;
   validate deterministic metric parity before fresh inference. No method is selected
   by these candidate domains' scores.

Primary full-corpus protocol and official negative-mask diagnostic stay separate.
LLM temporal judges are not invoked; no paid services or large new model is required
for preparation. Data access alone is not a completed independent evaluation.

Prepared commands (the default performs no network request):

```bash
uv run python experiments/fetch_nc9_tempo.py
uv run python experiments/fetch_nc9_tempo.py --fetch
```

Optional bounded alternative: add `--domain politics` (240024399bytes for all three files),
but150queries alone is not assumed sufficient for small effects. No dataset is silently
substituted based on its observed retrieval quality.
