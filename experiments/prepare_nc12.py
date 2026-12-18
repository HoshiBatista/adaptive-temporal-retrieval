"""Offline tokenizer-only preflight and frozen Company-trained deployment export."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from temporalproof.data.source import ARCHIVE_SHA256, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT
from temporalproof.retrieval.pair_tokenizer import LongestFirstPairTokenizer
from temporalproof.retrieval.reranker import MINILM, verify_model
from temporalproof.service.deployment import FrozenPipeline


def main():
    pipeline_path = Path("configs/experiments/nc12_service_pipeline.json")
    preflight_path = Path("experiments/results/nc12_pair_preflight_v1.json")
    if pipeline_path.exists() or preflight_path.exists():
        raise ValueError("prepared outputs exist; preserve original preregistration")
    previous = Path("artifacts/nc10_external_v1")
    plan = json.loads(Path("configs/experiments/nc9_external_v1.json").read_text())
    training = json.loads((previous / "final_model_manifest.json").read_text())
    if training["teacher_export_sha256"] != sha256_file(
        Path("experiments/results/nc9_matched_steps_v1.json")
    ):
        raise ValueError("original training teacher export changed")
    if sha256_file(previous / "router.json") != training["router_sha256"]:
        raise ValueError("training-only policy changed")
    pipeline = FrozenPipeline.model_validate(
        {
            "version": "nc12_service_v1",
            "encoder_checkpoint": "artifacts/router_nested_cuda_v1/inner0/r2b_checkpoint",
            "reranker_checkpoint": "artifacts/router_nested_cuda_v1/inner0/r3_checkpoint",
            "encoder_sha256": plan["e5_tuned_sha256"],
            "reranker_sha256": plan["ce_tuned_sha256"],
            "archive_sha256": ARCHIVE_SHA256,
            "split_sha256": sha256_file(DEFAULT_SPLIT),
            "training_manifest_sha256": sha256_file(previous / "final_model_manifest.json"),
            "training_queries": training["company_queries"],
            "company_training_only": True,
            "query_timestamp": "unknown",
            "pair_truncation": "longest_first",
            "policy": json.loads((previous / "router.json").read_text()),
        }
    )
    for path, digest in (
        (pipeline.encoder_checkpoint, pipeline.encoder_sha256),
        (pipeline.reranker_checkpoint, pipeline.reranker_sha256),
    ):
        if sha256_file(path / "model.safetensors") != digest:
            raise ValueError("deployment checkpoint mismatch")
    verify_model(MINILM.directory, MINILM)
    tokenizer = AutoTokenizer.from_pretrained(
        MINILM.directory, local_files_only=True, trust_remote_code=False
    )
    safe = LongestFirstPairTokenizer(tokenizer)
    raw = Path("data/raw/tempo/1dba7027d0afa628993c6dd794e9b68c657a6fac")
    counts = {}
    for domain in plan["domains"]:
        queries = pq.read_table(raw / f"examples/{domain}.parquet", columns=["query"])[
            "query"
        ].to_pylist()
        lengths = [len(t) for t in tokenizer(queries, add_special_tokens=False)["input_ids"]]
        paired = safe(queries, ["x"] * len(queries), truncation="only_second", max_length=384)
        assert all(len(row) <= 384 for row in paired["input_ids"])
        counts[domain] = {
            "queries": len(queries),
            "max_query_tokens": max(lengths),
            "median_query_tokens": float(np.median(lengths)),
            "query_alone_exceeds_pair_budget": sum(
                n + tokenizer.num_special_tokens_to_add(pair=True) > 384 for n in lengths
            ),
            "longest_first_successes": len(paired["input_ids"]),
        }
    pipeline_path.write_text(pipeline.model_dump_json(indent=2) + "\n")
    preflight_path.write_text(
        json.dumps(
            {
                "scope": "offline tokenizer/schema audit; no model inference or relevance metrics",
                "domains": counts,
                "pipeline_sha256": sha256_file(pipeline_path),
                "truncation_implementation_sha256": sha256_file(
                    Path("src/temporalproof/retrieval/pair_tokenizer.py")
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
