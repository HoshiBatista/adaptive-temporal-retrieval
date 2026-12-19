"""Available hash-pinned native TimelyRAG auto path on the fixed new encoder pilot."""

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import run_nc20_encoder as study
from analyze_nc20_encoder import contrast

from temporalproof.data.source import DEFAULT_ARCHIVE, MEMBER, sha256_file
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.timelyrag import automatic_rerank, load_reference, native_top_indices

ROOT = Path("artifacts/nc23_reference_v1")
PLAN = Path("configs/experiments/nc23_reference_v1.json")
PROTOCOL = Path("docs/nc23_reference_protocol.md")
EXPORT = Path("experiments/results/nc23_reference_v1.json")
MANIFEST = Path("configs/datasets/timelyrag_reference.json")
REFERENCE = Path("data/raw/timelyqa/5213a0c1743f23fd52a258005c3887aaf7e8cd0f")


def prepare():
    model_plan = study.pilot.read(study.PLAN)
    files = [
        Path("experiments/run_nc23_reference.py"),
        PROTOCOL,
        MANIFEST,
        study.ROOT / "reference/terminal.json",
        study.ROOT / "reference/corpus.npy",
        study.ROOT / "reference/queries.npy",
    ]
    pilot_plan = {
        "score_ids": model_plan["score_ids"],
        "hashes": model_plan["hashes"] | {str(p): sha256_file(p) for p in files},
        "source_snapshot_sha256": model_plan["source_snapshot_sha256"],
    }
    study.pilot.write_new(PLAN, pilot_plan)


def original_auto_only(reference, scores, ids, dits, dets, query, inserted):
    namespace = reference.original_functions
    evaluator, oracle = namespace["evaluate_ranking_ids"], namespace["rerank_with_alpha_grid"]
    captured = []

    class AutoBoundary(Exception):
        pass

    def stop_after_auto(topk, labels, k):
        captured.extend(topk)
        raise AutoBoundary

    def forbid_oracle(*args, **kwargs):
        raise AssertionError("real-query oracle must never execute")

    namespace["evaluate_ranking_ids"] = stop_after_auto
    namespace["rerank_with_alpha_grid"] = forbid_oracle
    qit = reference.utils.to_dt(inserted)
    qet, _ = reference.utils.extract_qet_from_query(query, qit_hint=qit)
    try:
        try:
            namespace["evaluate_2stage"](
                "parity",
                lambda _: scores,
                [{"query": query, "positive_ids": [-1], "qit": qit, "qet": qet}],
                ids,
                dets,
                dits,
            )
        except AutoBoundary:
            pass
        if not captured:
            raise ValueError("original automatic ranking not captured")
    finally:
        namespace["evaluate_ranking_ids"], namespace["rerank_with_alpha_grid"] = evaluator, oracle
    return captured


def reference_rows(plan):
    study.pilot.check(plan)
    reference = load_reference(REFERENCE, MANIFEST, sha256_file(MANIFEST))
    model_plan = study.pilot.read(study.PLAN)
    docs = study.pilot.documents()
    ids = sorted(docs)
    dits = np.array([reference.utils.to_dt(docs[d].doc_insert_time) for d in ids], dtype=object)
    dets = np.array([None] * len(ids), dtype=object)
    _, queries = study.pilot.projected_inputs(set(plan["score_ids"]))
    times = {}
    with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(MEMBER) as stream:
        for raw in stream:
            line = raw.decode()
            q = study.pilot.field(line, "index")
            if q in queries:
                match = re.search(r'"query_insert_time"\s*:\s*', line)
                times[q] = json.JSONDecoder().raw_decode(line, match.end())[0]
    _, _, lexical = study.input_data(model_plan["fit_ids"])
    vectors = np.load(study.ROOT / "reference/corpus.npy", mmap_mode="r")
    qvectors = np.load(study.ROOT / "reference/queries.npy")
    dense = dense_rankings(qvectors, vectors, np.array(ids), 300)
    position = {d: i for i, d in enumerate(ids)}
    rows = []
    for q, semantic in zip(plan["score_ids"], dense, strict=True):
        scores = np.zeros(len(ids))
        for hit in reciprocal_rank_fusion(
            [[Hit(d, 0) for d in lexical[q][:300]], semantic], 300, 60
        ):
            scores[position[hit.doc_id]] = hit.score
        row = {"query_id": q, "base": [ids[i] for i in native_top_indices(scores, 100)]}
        for variant, inserted in (("known", times[q]), ("unknown", None)):
            hits, info = automatic_rerank(
                reference, scores, ids, dits, dets, queries[q].strip(), inserted
            )
            original = original_auto_only(
                reference, scores, ids, dits, dets, queries[q].strip(), inserted
            )
            if [h.doc_id for h in hits[:10]] != original or set(row["base"]) != {
                h.doc_id for h in hits
            }:
                raise ValueError("native source parity or candidate pool changed")
            row[variant] = {"ranking": [h.doc_id for h in hits], "diagnostic": info}
        rows.append(row)
    return rows


def collect():
    plan = study.pilot.read(PLAN)
    if (
        ROOT.exists()
        or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    ):
        raise ValueError("new root and clean committed source required")
    rows = reference_rows(plan)
    ROOT.mkdir()
    study.pilot.write_new(ROOT / "ranks.json", rows)
    study.pilot.write_new(
        ROOT / "terminal.json",
        {
            "state": "finished",
            "plan_sha256": sha256_file(PLAN),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "ranks_sha256": sha256_file(ROOT / "ranks.json"),
            "source_parity_cases": 2 * len(rows),
            "real_gold_or_oracle_used_for_inference": False,
        },
    )


def evaluate():
    plan = study.pilot.read(PLAN)
    study.pilot.check(plan)
    terminal = study.pilot.read(ROOT / "terminal.json")
    if terminal["plan_sha256"] != sha256_file(PLAN) or terminal["ranks_sha256"] != sha256_file(
        ROOT / "ranks.json"
    ):
        raise ValueError("reference execution drift")
    rows = study.pilot.read(ROOT / "ranks.json")
    if [r["query_id"] for r in rows] != plan["score_ids"]:
        raise ValueError("reference score coverage differs")
    if reference_rows(plan) != rows:
        raise ValueError("source/embedding/automatic-rank replay differs")
    gold = study.pilot.projected_inputs(set(plan["score_ids"]), labels=True)
    values = {
        name: np.array(
            [
                ndcg_at_k(
                    r["base"] if name == "base" else r[name]["ranking"], gold[r["query_id"]], 10
                )
                for r in rows
            ]
        )
        for name in ("base", "known", "unknown")
    }
    model_plan = study.pilot.read(study.PLAN)
    groups = [model_plan["group_of"][str(q)] for q in plan["score_ids"]]
    return {
        "scope": (
            "Native source-path control on the fixed short-budget encoder; "
            "Company train development"
        ),
        "plan_sha256": sha256_file(PLAN),
        "terminal_sha256": sha256_file(ROOT / "terminal.json"),
        "queries": len(rows),
        "groups": len(set(groups)),
        "native_source_parity_cases": terminal["source_parity_cases"],
        "mean_ndcg10": {k: float(v.mean()) for k, v in values.items()},
        "primary_known_auto_minus_native_base": contrast(
            values["known"], values["base"], groups, 1
        ),
        "unknown_auto_minus_base_descriptive": float((values["unknown"] - values["base"]).mean()),
        "candidate_pool_unchanged": True,
        "real_query_oracle_executed": False,
        "tempretriever_or_qtie_full_reproduction": False,
        "native_applicability_established": False,
        "service_changed": False,
        "warning": (
            "Matched code path only; native NumPy ties, insertion proxies and compact E5 "
            "differ from full published benchmark settings."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "evaluate", "verify"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "collect":
        collect()
    else:
        result = evaluate()
        if action == "verify":
            if result != study.pilot.read(EXPORT):
                raise ValueError("reference replay differs")
            print("NC23 committed source/ranks/gold/paired-interval replay passed")
        else:
            study.pilot.write_new(EXPORT, result)
            print(json.dumps(result["primary_known_auto_minus_native_base"]))
