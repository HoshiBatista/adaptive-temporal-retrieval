"""Known Ko-StrategyQA development transfer of fixed reference and anchored encoders."""

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import nc17_transfer_data as data
import numpy as np
import run_nc17_transfer as original
import run_nc20_encoder as study
from analyze_nc20_encoder import checked, contrast

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion

ROOT = Path("artifacts/nc22_external_v1")
EXPORT = Path("experiments/results/nc22_encoder_v1.json")


def collect():
    plan = study.pilot.read(study.PLAN)
    study.check_base(plan)
    ko = study.pilot.read(original.PLAN)
    original.check_inputs(ko)
    if (
        ROOT.exists()
        or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    ):
        raise ValueError("new external root and committed clean source required")
    for name in ("reference", "anchored"):
        terminal = study.pilot.read(study.ROOT / name / "terminal.json")
        if (
            sha256_file(study.ROOT / name / "checkpoint/model.safetensors")
            != terminal["checkpoint_sha256"]
        ):
            raise ValueError("fixed checkpoint drift")
    ROOT.mkdir()
    start = time.monotonic()
    corpus, queries = data.inputs()
    names = sorted(corpus["ko"])
    if names != study.pilot.read(original.ROOT / "document_ids.json"):
        raise ValueError("same parallel corpus required")
    texts = [(corpus["ko"][d]["title"] + " " + corpus["ko"][d]["text"]).strip() for d in names]
    sparse = study.pilot.read(original.ROOT / "lexical_ko.json")
    previous_terminal = study.pilot.read(original.ROOT / "terminal.json")
    if (
        sha256_file(original.ROOT / "lexical_ko.json")
        != previous_terminal["hashes"]["lexical_ko.json"]
    ):
        raise ValueError("fixed lexical cache drift")
    for name in ("reference", "anchored"):
        model = study.encoder(study.ROOT / name / "checkpoint")
        vectors = model.encode(texts, kind="passage", max_length=512, batch_size=64)
        qvectors = model.encode(
            [queries["ko"][q] for q in ko["queries"]], kind="query", max_length=128, batch_size=64
        )
        np.save(ROOT / f"{name}_corpus.npy", vectors)
        np.save(ROOT / f"{name}_queries.npy", qvectors)
        dense = dense_rankings(qvectors, vectors, np.arange(len(names)), 300)
        ranks = []
        for q, lexical, semantic in zip(ko["queries"], sparse, dense, strict=True):
            hybrid = reciprocal_rank_fusion([[Hit(d, 0) for d in lexical], semantic], 100, 60)
            ranks.append(
                {
                    "query_id": q,
                    "dense": [h.doc_id for h in semantic],
                    "hybrid": [h.doc_id for h in hybrid],
                }
            )
        study.pilot.write_new(ROOT / f"{name}_rankings.json", ranks)
        del model, vectors, qvectors, dense
        gc.collect()
        import torch

        torch.cuda.empty_cache()
        print(json.dumps({"external_finished": name}), flush=True)
    original.check_inputs(ko)
    study.pilot.write_new(
        ROOT / "terminal.json",
        {
            "state": "finished",
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "plan_sha256": sha256_file(study.PLAN),
            "ko_plan_sha256": sha256_file(original.PLAN),
            "script_sha256": sha256_file(Path(__file__)),
            "elapsed_seconds": time.monotonic() - start,
            "score_gold_loaded_during_collection": False,
            "hashes": {p.name: sha256_file(p) for p in ROOT.iterdir() if p.is_file()},
        },
    )


def evaluate():
    plan = study.pilot.read(study.PLAN)
    base = study.check_base(plan)
    ko = study.pilot.read(original.PLAN)
    original.check_inputs(ko)
    terminal = study.pilot.read(ROOT / "terminal.json")
    if (
        terminal["plan_sha256"] != sha256_file(study.PLAN)
        or terminal["ko_plan_sha256"] != sha256_file(original.PLAN)
        or terminal["script_sha256"] != sha256_file(Path(__file__))
    ):
        raise ValueError("external source/plan drift")
    for name, digest in terminal["hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("external trace drift")
    lookup = {d: i for i, d in enumerate(study.pilot.read(original.ROOT / "document_ids.json"))}
    sparse = study.pilot.read(original.ROOT / "lexical_ko.json")
    all_ranks = {}
    company = {}
    for name in ("reference", "anchored"):
        company[name], _ = checked(name, plan, base)
        semantic = dense_rankings(
            np.load(ROOT / f"{name}_queries.npy"),
            np.load(ROOT / f"{name}_corpus.npy", mmap_mode="r"),
            np.arange(len(lookup)),
            300,
        )
        ranks = study.pilot.read(ROOT / f"{name}_rankings.json")
        if [r["query_id"] for r in ranks] != ko["queries"]:
            raise ValueError("external query coverage differs")
        for row, dense, lexical in zip(ranks, semantic, sparse, strict=True):
            hybrid = reciprocal_rank_fusion([[Hit(d, 0) for d in lexical], dense], 100, 60)
            if row["dense"] != [h.doc_id for h in dense] or row["hybrid"] != [
                h.doc_id for h in hybrid
            ]:
                raise ValueError("external rank replay differs")
        all_ranks[name] = ranks
    gold = {q: set() for q in ko["queries"]}
    for row in data.rows(data.RAW / "qrels/dev.jsonl"):
        gold[row["query-id"]].add(lookup[row["corpus-id"]])
    metrics = {
        name: {
            "ndcg10": np.array([ndcg_at_k(r["hybrid"], gold[r["query_id"]], 10) for r in rows]),
            "recall100": np.array(
                [recall_at_k(r["hybrid"], gold[r["query_id"]], 100) for r in rows]
            ),
        }
        for name, rows in all_ranks.items()
    }
    cg = [plan["group_of"][str(q)] for q in plan["score_ids"]]
    kg = [ko["group_of"][q] for q in ko["queries"]]
    return {
        "scope": "Fixed lambda1 anchor short-budget Company and already-observed KO development",
        "plan_sha256": sha256_file(study.PLAN),
        "external_terminal_sha256": sha256_file(ROOT / "terminal.json"),
        "company_queries": len(cg),
        "external_queries": len(kg),
        "external_groups": len(set(kg)),
        "primary_family": {
            "anchor_minus_reference_company": contrast(
                company["anchored"]["hybrid"]["ndcg10"],
                company["reference"]["hybrid"]["ndcg10"],
                cg,
                2,
            ),
            "anchor_minus_reference_ko": contrast(
                metrics["anchored"]["ndcg10"], metrics["reference"]["ndcg10"], kg, 2
            ),
        },
        "external_means": {
            name: {k: float(v.mean()) for k, v in vals.items()} for name, vals in metrics.items()
        },
        "company_means": {
            name: {k: float(v.mean()) for k, v in vals["hybrid"].items()}
            for name, vals in company.items()
        },
        "reserved_outcomes_opened": False,
        "service_changed": False,
        "warning": (
            "No HPO or fresh confirmation; "
            "no guaranteed retention, NI, temporal validity or transfer to TEMPO."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "evaluate", "verify"))
    action = parser.parse_args().action
    if action == "collect":
        collect()
    else:
        result = evaluate()
        if action == "verify":
            if result != study.pilot.read(EXPORT):
                raise ValueError("anchor replay differs")
            print("NC22 source/checkpoint/corpus/rank/gold/group replay passed")
        else:
            study.pilot.write_new(EXPORT, result)
            print(json.dumps(result["primary_family"]))
