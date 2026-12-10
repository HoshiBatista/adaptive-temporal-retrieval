# NC9-E auxiliary year-ablation probe

Fixed after structural audit but BEFORE retrieval outcomes. Same40SHA256-selected
human-annotated TimeQA train articles,160questions. These rows are audit/development,
not fresh confirmation. All other TimeQA splits remain unopened.

Within each provided article, retrieve original paragraphs using existing rank_bm25
adapter, fixed k1=1.5,b=.75,epsilon=.25. Tokenize Unicode words/casefold, no stemming.
Two conditions: original question and same question with the audited four-digit YEAR
regex removed. No model fitting/HPO, synthetic labels or modified original texts.

Gold is the published answer's paragraph anchor(s), validated via character spans.
This derived paragraph-anchor relevance protocol is incomplete and is NOT official
TimeQA reading-comprehension evaluation or full-corpus evidence retrieval.
Save all rankings before metrics. Primary original-minus-year-removed nDCG10,
paired article-group bootstrap2000draws, seed1729,95%CI/family1; Recall10 descriptive.
Report query-year coverage, gains/regressions/ties and all strict date-pair cases.
Only one exact-template/different-year pair was found by the frozen audit; no
population claim about paired historical correctness can be made from that one pair.

This measures sensitivity to query years under published answer anchors. It does NOT
establish native valid-time applicability, robustness to future KB insertion, novelty,
or transfer to Company Policies. That separate capability remains open without labels.
Small CPU BM25 job only; encoders and expensive reranking remain on the authorized GPU.
