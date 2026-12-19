"""Pinned paired-language retrieval inputs; no model selection or raw redistribution."""

import json
import re
from collections import Counter
from pathlib import Path

from run_nc16_candidates import projected_inputs

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, normalize, query_template

RAW = Path("data/raw/nc17_strategyqa_v1")
AUDIT = Path("experiments/results/nc17_transfer_audit_v1.json")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs():
    corpus = {
        lang: {r["_id"]: r for r in rows(RAW / name)}
        for lang, name in (("ko", "corpus.jsonl"), ("en", "corpus-en.jsonl"))
    }
    queries = {
        lang: {r["_id"]: r["text"] for r in rows(RAW / name)}
        for lang, name in (("ko", "queries.jsonl"), ("en", "queries-en.jsonl"))
    }
    return corpus, queries


def groups_for(ids, queries):
    parent = {q: q for q in ids}

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    seen = {}
    for q in ids:
        if not re.fullmatch(r"[0-9a-f]{20}_\d+", q):
            raise ValueError("unrecognized upstream unit-query identity")
        for key in [("original", q.rsplit("_", 1)[0])] + [
            (lang, query_template(queries[lang][q])) for lang in ("ko", "en")
        ]:
            if key in seen:
                a, b = root(q), root(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = q
    return {q: root(q) for q in ids}


def inspect():
    import pyarrow.parquet as pq

    corpus, queries = inputs()
    dev, train = rows(RAW / "qrels/dev.jsonl"), rows(RAW / "qrels/train.jsonl")
    if set(corpus["ko"]) != set(corpus["en"]) or set(queries["ko"]) != set(queries["en"]):
        raise ValueError("language pairs have different ID coverage")
    if len(corpus["ko"]) != 9251 or len(queries["ko"]) != 2833:
        raise ValueError("unexpected paired source cardinality")
    ids = sorted({r["query-id"] for r in dev})
    train_ids = {r["query-id"] for r in train}
    if len(ids) != 592 or len(dev) != 1145 or set(ids) & train_ids:
        raise ValueError("source split coverage/overlap differs")
    all_pairs = {(r["query-id"], r["corpus-id"]) for r in dev + train}
    if len(all_pairs) != len(dev) + len(train) or {r["score"] for r in dev + train} != {1}:
        raise ValueError("nonbinary or duplicate published judgments")
    if any(r["query-id"] not in queries["ko"] or r["corpus-id"] not in corpus["ko"] for r in dev):
        raise ValueError("unresolved published relevance link")
    train_missing_queries = sum(r["query-id"] not in queries["ko"] for r in train)
    if any(r["corpus-id"] not in corpus["ko"] for r in train):
        raise ValueError("unresolved source-training corpus link")
    parent_dev = json.loads((RAW / "ko-strategy-qa_dev.json").read_text())
    roots = {q.rsplit("_", 1)[0] for q in ids}
    if not roots <= parent_dev.keys():
        raise ValueError("unit question IDs do not resolve to publisher dev IDs")
    tree = json.loads((RAW / "mteb_tree.json").read_text())
    for r in tree:
        if r.get("lfs"):
            if sha256_file(RAW / "mteb" / r["path"]) != r["lfs"]["oid"]:
                raise ValueError("MTEB parquet differs from upstream LFS hash")

    def mirror(name):
        return pq.read_table(RAW / "mteb" / name / "dev-00000-of-00001.parquet").to_pylist()

    if {r["_id"]: r for r in mirror("corpus")} != corpus["ko"]:
        raise ValueError("conversion Korean corpus differs from MTEB pinned corpus")
    if {r["_id"]: r["text"] for r in mirror("queries")} != {q: queries["ko"][q] for q in ids}:
        raise ValueError("MTEB query text/ID equivalence failed")

    def key(r):
        return r["query-id"], r["corpus-id"], r["score"]

    if {key(r) for r in mirror("qrels")} != {key(r) for r in dev}:
        raise ValueError("MTEB published qrels equivalence failed")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    company_docs, company_queries = projected_inputs(set(split.query_ids("train")))
    query_set = {normalize(q) for q in company_queries.values()}
    docs_set = {normalize(t) for t in company_docs.values()}
    groups = groups_for(ids, queries)
    sample = sorted(train_ids & queries["ko"].keys())[:50]
    return {
        "queries": ids,
        "group_of": groups,
        "groups": len(set(groups.values())),
        "original_dev_question_roots": len(roots),
        "parent_dev_questions": len(parent_dev),
        "corpus_each_language": len(corpus["ko"]),
        "all_queries_each_language": len(queries["ko"]),
        "dev_qrels": len(dev),
        "train_qrels": len(train),
        "train_qrel_missing_query_references": train_missing_queries,
        "dev_train_query_overlap": 0,
        "qrel_grades": [1],
        "mteb_ko_corpus_queries_qrels_exact_match": True,
        "train50_schema": sorted(queries["ko"][sample[0]])
        if isinstance(queries["ko"][sample[0]], dict)
        else {"query": "string", "corpus": "_id/title/text", "qrels": "query-id/corpus-id/score"},
        "train50_queries_with_hangul": sum(
            bool(re.search("[가-힣]", queries["ko"][q])) for q in sample
        ),
        "dev_positive_cardinality": dict(
            Counter(str(sum(r["query-id"] == q for r in dev)) for q in ids)
        ),
        "exact_company_train_query_overlap": {
            lang: sum(normalize(queries[lang][q]) in query_set for q in ids)
            for lang in ("ko", "en")
        },
        "exact_company_corpus_text_overlap": {
            lang: sum(normalize(d["text"]) in docs_set for d in corpus[lang].values())
            for lang in ("ko", "en")
        },
        "semantic_overlap_or_pretraining_decontamination_established": False,
        "rights_note": (
            "Publisher Apache2.0; MTEB metadata CC-BY4.0; source texts retain own rights. "
            "Raw not redistributed."
        ),
        "task_note": "Translated evidence retrieval; no native-validity or QA-accuracy claim.",
        "input_sha256": {str(p): sha256_file(p) for p in sorted(RAW.rglob("*")) if p.is_file()},
    }


if __name__ == "__main__":
    result = inspect()
    with AUDIT.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("queries", "group_of", "input_sha256")}
        )
    )
