"""Retrospective fixed-pool query-retention diagnostic, separate from frozen transfer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.selective_latency import selective_fusion

ROOT = Path("artifacts/nc13_long_query_v1")
PLAN = Path("configs/experiments/nc13_long_query_v1.json")
EXPORT = Path("experiments/results/nc13_long_query_v1.json")
ORIGIN = Path("artifacts/nc12_external_v1/history")
RAW = Path("data/raw/tempo/1dba7027d0afa628993c6dd794e9b68c657a6fac")


class QueryPairTokenizer:
    """Direct query token IDs, identical pair/document budgets, original special tokens."""

    def __init__(self, base, query, arm):
        if arm not in ("head", "head_tail"):
            raise ValueError("unsupported retention arm")
        if base.padding_side != "right" or base.num_special_tokens_to_add(pair=True) != 4:
            raise ValueError("expected original right-padded four-special-token pair")
        self.base, self.query = base, query
        ids = base(query, add_special_tokens=False)["input_ids"]
        self.query_ids = ids[:128] if arm == "head" or len(ids) <= 128 else ids[:64] + ids[-64:]
        self.cls, self.sep = base.cls_token_id, base.sep_token_id
        a = base("probe", add_special_tokens=False)["input_ids"]
        b = base("document", add_special_tokens=False)["input_ids"]
        if base("probe", "document")["input_ids"] != [self.cls] + a + [self.sep, self.sep] + b + [
            self.sep
        ]:
            raise ValueError("unexpected original pair template")

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, queries, passages, **options):
        if any(q != self.query for q in queries) or options.get("max_length") != 384:
            raise ValueError("locked query/pair budget mismatch")
        budget = 384 - len(self.query_ids) - 4
        docs = self.base(
            list(passages), add_special_tokens=False, truncation=True, max_length=budget
        )["input_ids"]
        ids = [[self.cls] + self.query_ids + [self.sep, self.sep] + d + [self.sep] for d in docs]
        return self.base.pad(
            {"input_ids": ids, "attention_mask": [[1] * len(r) for r in ids]},
            padding=True,
            return_tensors="pt",
        )


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from temporalproof.retrieval.reranker import MINILM, verify_model

    if PLAN.exists():
        raise ValueError("selection plan already exists")
    verify_model(MINILM.directory, MINILM)
    tokenizer = AutoTokenizer.from_pretrained(
        MINILM.directory, local_files_only=True, trust_remote_code=False
    )
    rows = pq.read_table(RAW / "examples/history.parquet", columns=["id", "query"]).to_pylist()
    lengths = {
        r["id"]: len(tokenizer(r["query"], add_special_tokens=False)["input_ids"]) for r in rows
    }

    def key(q):
        return hashlib.sha256(f"1729:{q}".encode()).digest()

    long = sorted((q for q, n in lengths.items() if n >= 128), key=key)[:24]
    short = sorted((q for q, n in lengths.items() if n < 128), key=key)[:8]
    if len(long) != 24 or len(short) != 8:
        raise ValueError("predeclared sample unavailable")
    ids = long + short
    ranks = {
        r["query_id"]: r["rankings"]["tuned_hybrid"]
        for r in (json.loads(s) for s in (ORIGIN / "rankings.jsonl").read_text().splitlines())
        if r["query_id"] in ids
    }
    doc_ids = json.loads((ORIGIN / "document_ids.json").read_text())
    selected = {doc_ids[d]: d for q in ids for d in ranks[q][:100]}
    texts = {}
    for batch in pq.ParquetFile(RAW / "documents/history.parquet").iter_batches(
        batch_size=2048, columns=["id", "content"]
    ):
        for r in batch.to_pylist():
            if r["id"] in selected:
                texts[selected[r["id"]]] = r["content"]
    group_rows = json.loads(
        Path("artifacts/research_nc9_20261210/tempo_group_plan.json").read_text()
    )["queries"]
    groups = {
        r["query_id"]: r["group"] for r in group_rows if r["domain"] == "history" and r["eligible"]
    }
    ROOT.mkdir(exist_ok=False)
    inputs = {
        "queries": {r["id"]: r["query"] for r in rows if r["id"] in ids},
        "passages": texts,
        "fast": ranks,
    }
    (ROOT / "input.json").write_text(json.dumps(inputs))
    plan = {
        "scope": "retrospective previously observed history; no main-policy change",
        "long_ids": long,
        "short_ids": short,
        "query_ce_tokens": lengths,
        "group_of": {q: groups[q] for q in ids},
        "input_sha256": sha256_file(ROOT / "input.json"),
        "original_trace_sha256": sha256_file(ORIGIN / "ce_tuned_traces.jsonl"),
        "tokenizer_sha256": sha256_file(MINILM.directory / "tokenizer.json"),
        "weights_sha256": json.loads(Path("configs/experiments/nc9_external_v1.json").read_text())[
            "ce_tuned_sha256"
        ],
    }
    PLAN.write_text(json.dumps(plan, indent=2) + "\n")


def main():
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder
    from temporalproof.retrieval.reranker import MINILM

    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit selection/code before GPU")
    plan = json.loads(PLAN.read_text())
    if sha256_file(ROOT / "input.json") != plan["input_sha256"]:
        raise ValueError("input drift")
    if sha256_file(ORIGIN / "ce_tuned_traces.jsonl") != plan["original_trace_sha256"]:
        raise ValueError("cached original CE trace drift")
    inputs = json.loads((ROOT / "input.json").read_text())
    ids = plan["long_ids"] + plan["short_ids"]
    model = PortableCrossEncoder(
        Path("artifacts/router_nested_cuda_v1/inner0/r3_checkpoint"), device="cuda"
    )
    if model.weights_sha256 != plan["weights_sha256"]:
        raise ValueError("model drift")
    base = model.tokenizer
    if sha256_file(MINILM.directory / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("tokenizer drift")
    original = {
        r["query_id"]: r
        for r in (
            json.loads(s) for s in (ORIGIN / "ce_tuned_traces.jsonl").read_text().splitlines()
        )
    }
    outputs = {}
    with (ROOT / "traces.jsonl").open("x") as trace:
        for q in ids:
            fast = inputs["fast"][q]
            docs = [inputs["passages"][str(d)] for d in fast[:100]]
            outputs[q] = {}
            for arm in ("head", "head_tail"):
                model.tokenizer = QueryPairTokenizer(base, inputs["queries"][q], arm)
                values, seconds = model.score(
                    inputs["queries"][q], docs, max_length=384, batch_size=64
                )
                if q in plan["short_ids"] and not np.allclose(
                    values, original[q]["logits"], atol=1e-5, rtol=0
                ):
                    raise ValueError("short-query control parity failed")
                ranking = selective_fusion(
                    fast, dict(zip(fast[:100], values.tolist(), strict=True)), 100
                )
                outputs[q][arm] = {
                    "logits": values.tolist(),
                    "ranking": ranking,
                    "seconds": seconds,
                }
                model.release_cache()
            trace.write(json.dumps({"query_id": q, "arms": outputs[q]}) + "\n")
            trace.flush()
    result = evaluate(outputs, plan)
    EXPORT.write_text(
        json.dumps(
            {
                "scope": "retrospective fixed-pool32query diagnostic; not fresh transfer",
                "source": source,
                "plan_sha256": sha256_file(PLAN),
                "traces_sha256": sha256_file(ROOT / "traces.jsonl"),
                "long_queries": 24,
                "short_controls": 8,
                **result,
                "short_control_logits_match_original": True,
                "main_external_policy_changed": False,
            },
            indent=2,
        )
        + "\n"
    )


def evaluate(outputs, plan):
    # Predictions for both arms freeze before reading gold, which is evaluation-only.
    import pyarrow.parquet as pq
    from nc9_analysis import contrast

    ids = plan["long_ids"] + plan["short_ids"]
    lookup = {d: i for i, d in enumerate(json.loads((ORIGIN / "document_ids.json").read_text()))}
    gold = {
        r["id"]: {lookup[d] for d in r["gold_ids"]}
        for r in pq.read_table(
            RAW / "examples/history.parquet", columns=["id", "gold_ids"]
        ).to_pylist()
        if r["id"] in ids
    }
    quality = {
        arm: {q: ndcg_at_k(outputs[q][arm]["ranking"], gold[q], 10) for q in ids}
        for arm in ("head", "head_tail")
    }
    selected = plan["long_ids"]
    primary = contrast(
        np.array([quality["head_tail"][q] for q in selected]),
        np.array([quality["head"][q] for q in selected]),
        [str(plan["group_of"][q]) for q in selected],
        1,
    )
    return {
        "primary_head_tail_minus_head": primary,
        "means": {arm: float(np.mean([quality[arm][q] for q in selected])) for arm in quality},
    }


def verify():
    from finalize_nc9_after_runs import same

    result = json.loads(EXPORT.read_text())
    plan = json.loads(PLAN.read_text())
    for path, digest in (
        (PLAN, result["plan_sha256"]),
        (ROOT / "traces.jsonl", result["traces_sha256"]),
        (ROOT / "input.json", plan["input_sha256"]),
        (ORIGIN / "ce_tuned_traces.jsonl", plan["original_trace_sha256"]),
    ):
        if sha256_file(path) != digest:
            raise ValueError("diagnostic artifact drift")
    inputs = json.loads((ROOT / "input.json").read_text())
    rows = [json.loads(s) for s in (ROOT / "traces.jsonl").read_text().splitlines()]
    same([r["query_id"] for r in rows], plan["long_ids"] + plan["short_ids"])
    original = {
        r["query_id"]: r
        for r in (
            json.loads(s) for s in (ORIGIN / "ce_tuned_traces.jsonl").read_text().splitlines()
        )
    }
    outputs = {r["query_id"]: r["arms"] for r in rows}
    for q, arms in outputs.items():
        fast = inputs["fast"][q]
        for arm in ("head", "head_tail"):
            values = np.asarray(arms[arm]["logits"])
            if values.shape != (100,) or not np.isfinite(values).all():
                raise ValueError("invalid logits")
            same(
                selective_fusion(fast, dict(zip(fast[:100], values.tolist(), strict=True)), 100),
                arms[arm]["ranking"],
            )
            if q in plan["short_ids"] and not np.allclose(
                values, original[q]["logits"], atol=1e-5, rtol=0
            ):
                raise ValueError("short control replay failed")
    for key, value in evaluate(outputs, plan).items():
        same(result[key], value)
    print(json.dumps({"queries_replayed": len(rows), "result_sha256": sha256_file(EXPORT)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    prepare() if args.prepare else verify() if args.verify else main()
