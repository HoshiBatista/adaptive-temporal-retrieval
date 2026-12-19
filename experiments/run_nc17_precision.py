"""Same-deployment train-only precision pilot; no threshold fitting or NI claim."""

import argparse
import json
import signal
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from plan_nc14_precision import planning
from run_nc16_candidates import field, projected_inputs, read, rows, write_new

from temporalproof.data.source import DEFAULT_ARCHIVE, MEMBER, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.features import extract_features
from temporalproof.service.deployment import FrozenPipeline, FrozenRouter
from temporalproof.service.engine import DomainIndex, EngineConfig, Passage, SearchEngine, ranked

ROOT = Path("artifacts/nc17_precision_v1")
PLAN = Path("configs/experiments/nc17_precision_v1.json")
PIPELINE = Path("configs/experiments/nc12_service_pipeline.json")
PROTOCOL = Path("docs/nc17_precision_protocol.md")
EXPORT = Path("experiments/results/nc17_precision_v1.json")


def documents():
    result = {}
    with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(MEMBER) as stream:
        for line in stream:
            for d in field(line.decode(), "docs_ko"):
                doc = Document.model_validate(d)
                result[doc.global_doc_id] = doc
    return dict(sorted(result.items()))


def prepare():
    inner = read(Path("artifacts/router_nested_cuda_v1/inner0/fold.json"))
    outer = read(Path("artifacts/router_nested_cuda_v1/outer/fold.json"))
    ids = sorted(outer["score_ids"])
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    blocked = set(inner["fit_ids"]) | set(inner["score_ids"])
    if len(ids) != 408 or not set(ids) <= set(split.query_ids("train")) or set(ids) & blocked:
        raise ValueError("requires independent official-train score IDs")
    if any(set(g) & set(ids) and set(g) & blocked for g in split.groups["train"]):
        raise ValueError("model/router fit group leakage")
    deployment = FrozenPipeline.model_validate_json(PIPELINE.read_text())
    cache = next(Path("artifacts/nc12_service_cache").glob("company_policies-fcad*.npy"))
    reference = read(Path("configs/experiments/nc16_candidates_v1.json"))
    lexical_path = Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl")
    for path in (cache, lexical_path):
        if sha256_file(path) != reference["hashes"][str(path)]:
            raise ValueError("previously verified corpus/lexical cache lineage drift")
    files = [
        DEFAULT_ARCHIVE,
        DEFAULT_SPLIT,
        PIPELINE,
        PROTOCOL,
        cache,
        Path("artifacts/router_nested_cuda_v1/inner0/fold.json"),
        Path("artifacts/router_nested_cuda_v1/outer/fold.json"),
        Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"),
        Path("experiments/plan_nc14_precision.py"),
        Path("experiments/run_nc16_candidates.py"),
        Path("experiments/run_nc17_precision.py"),
    ]
    for path, expected in (
        (deployment.encoder_checkpoint, deployment.encoder_sha256),
        (deployment.reranker_checkpoint, deployment.reranker_sha256),
    ):
        weight = path / "model.safetensors"
        if sha256_file(weight) != expected:
            raise ValueError("deployment weights drift")
        files.extend([weight, path / "config.json"])
    group = {str(q): str(min(g)) for g in split.groups["train"] for q in g if q in ids}
    write_new(
        PLAN,
        {
            "ids": ids,
            "group_of": group,
            "cache": str(cache),
            "hashes": {str(p): sha256_file(p) for p in files},
            "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        },
    )


def check(plan):
    for name, digest in plan["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError("frozen precision input drift")
    if source_snapshot(Path.cwd())["source_snapshot_sha256"] != plan["source_snapshot_sha256"]:
        raise ValueError("core source drift")


def run():
    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.service.loader import _Encoder, _Reranker

    plan = read(PLAN)
    check(plan)
    if (
        ROOT.exists()
        or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    ):
        raise ValueError("new root and clean committed source required")
    ROOT.mkdir()
    started = time.monotonic()
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    def stop(signum, frame):
        raise KeyboardInterrupt("precision pilot interrupted")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        deployment = FrozenPipeline.model_validate_json(PIPELINE.read_text())
        docs = documents()
        _, queries = projected_inputs(set(plan["ids"]))
        lexical = {
            r["query_id"]: r["hits"]
            for r in rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
        }
        by_text = {queries[q]: lexical[q] for q in plan["ids"]}
        if any(by_text[queries[q]] != lexical[q] for q in plan["ids"]):
            raise ValueError("identical query text has inconsistent cached BM25 scores")

        class CachedLexical:
            def scores(self, query):
                scores = np.full(len(docs), -np.inf)
                for d, s in by_text[query]:
                    scores[positions[int(d)]] = s
                return scores

        class CaptureEncoder(_Encoder):
            def encode_query(self, text):
                self.last = super().encode_query(text)
                return self.last

        class CaptureCE(_Reranker):
            pairs = 0

            def score(self, query, passages):
                values = super().score(query, passages)
                self.pairs += len(passages)
                return values

        class CaptureRouter(FrozenRouter):
            def decide(self, method, query, features):
                self.features = features
                self.pairs_before = ce.pairs
                return super().decide(method, query, features)

        doc_ids = np.array(list(docs), dtype=np.int64)
        positions = {int(d): i for i, d in enumerate(doc_ids)}
        encoder = CaptureEncoder(None, "cuda", deployment)
        ce = CaptureCE(None, "cuda", deployment)
        router = CaptureRouter(deployment.policy, sha256_file(PIPELINE))
        index = DomainIndex(
            "company_policies",
            {d: Passage(d, x.text, x.title, x.doc_insert_time) for d, x in docs.items()},
            {},
            CachedLexical(),
            np.load(plan["cache"], allow_pickle=False),
        )
        engine = SearchEngine(
            {index.name: index},
            encoder=encoder,
            reranker=ce,
            router=router,
            config=EngineConfig(alpha=deployment.alpha),
        )
        vectors = []
        with (ROOT / "traces.jsonl").open("x") as stream:
            for i, q in enumerate(plan["ids"]):
                if time.monotonic() - started > 900:
                    raise TimeoutError("pilot cap exceeded")
                result = engine.search(index.name, queries[q], ["fast", "global_fused", "adaptive"])
                if result.gold is not None or result.metrics:
                    raise ValueError("gold leaked into engine")
                vectors.append(encoder.last)
                stream.write(
                    json.dumps(
                        {
                            "query_id": q,
                            "rankings": result.rankings,
                            "ce_logits": result.ce_scores,
                            "features": router.features,
                            "route": result.routing["adaptive"],
                            "pairs_before_route": router.pairs_before,
                            "pairs_after": ce.pairs,
                        }
                    )
                    + "\n"
                )
                stream.flush()
                if (i + 1) % 50 == 0:
                    print(json.dumps({"queries_finished": i + 1, "total": 408}), flush=True)
        np.save(ROOT / "queries.npy", np.asarray(vectors))
        check(plan)
        write_new(
            ROOT / "terminal.json",
            {
                "state": "finished",
                "source_commit": source_commit,
                "plan_sha256": sha256_file(PLAN),
                "elapsed_seconds": time.monotonic() - started,
                "hardware": device_profile(ce.model.torch, "cuda"),
                "actual_ce_pairs": ce.pairs,
                "hashes": {p.name: sha256_file(p) for p in ROOT.iterdir() if p.is_file()},
                "shared_ce_request_not_latency_comparison": True,
            },
        )
    except BaseException as exc:
        write_new(ROOT / "failed.json", {"state": "failed", "exception_type": type(exc).__name__})
        raise


def evaluate():
    plan, terminal = read(PLAN), read(ROOT / "terminal.json")
    check(plan)
    if terminal["state"] != "finished" or terminal["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("unfinished pilot")
    for name, digest in terminal["hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("precision trace drift")
    traces = rows(ROOT / "traces.jsonl")
    if [r["query_id"] for r in traces] != plan["ids"]:
        raise ValueError("trace coverage differs")
    docs = documents()
    _, queries = projected_inputs(set(plan["ids"]))
    gold = projected_inputs(set(plan["ids"]), labels=True)
    lexical = {
        r["query_id"]: r["hits"]
        for r in rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
    }
    vectors = np.load(plan["cache"], mmap_mode="r")
    qvectors = np.load(ROOT / "queries.npy")
    deployment = FrozenPipeline.model_validate_json(PIPELINE.read_text())
    router = FrozenRouter(deployment.policy, sha256_file(PIPELINE))
    values = {m: [] for m in ("fast", "global_fused", "adaptive")}
    deep = 0
    for i, r in enumerate(traces):
        q = r["query_id"]
        sparse = [Hit(int(d), s) for d, s in lexical[q]]
        dense = ranked(vectors @ qvectors[i], np.array(list(docs), dtype=np.int64), 300)
        hybrid = reciprocal_rank_fusion([sparse, dense], 300, 60)
        fast = [h.doc_id for h in hybrid]
        features = feature_row(
            extract_features(queries[q], None, sparse, dense, hybrid, docs),
            version_features(queries[q], [docs[d].text for d in fast[:10]]),
        )
        if r["features"] != features or fast != r["rankings"]["fast"]:
            raise ValueError("features/fast replay mismatch")
        route = router.decide("adaptive", queries[q], features)
        route["required_ce_pairs"] = 100 if route["deep"] else 0
        if (
            route != r["route"]
            or r["pairs_before_route"] != i * 100
            or r["pairs_after"] != (i + 1) * 100
        ):
            raise ValueError("routing or actual call order mismatch")
        fused = selective_fusion(fast, {int(d): v for d, v in r["ce_logits"].items()}, 100)
        if fused != r["rankings"]["global_fused"] or r["rankings"]["adaptive"] != (
            fused if route["deep"] else fast
        ):
            raise ValueError("logits/fusion/policy replay mismatch")
        deep += route["deep"]
        for m in values:
            values[m].append(ndcg_at_k(r["rankings"][m], gold[q], 10))
    delta = np.array(values["adaptive"]) - np.array(values["global_fused"])
    groups = [plan["group_of"][str(q)] for q in plan["ids"]]
    return {
        "scope": "Same frozen deployment on disjoint official-train development queries",
        "source_commit": terminal["source_commit"],
        "plan_sha256": sha256_file(PLAN),
        "terminal_sha256": sha256_file(ROOT / "terminal.json"),
        "planning": planning(delta, groups),
        "paired_group_interval_95": grouped_interval_at(delta, groups, 1729, 2000, 0.95),
        "mean_ndcg10": {m: float(np.mean(v)) for m, v in values.items()},
        "deep_queries": int(deep),
        "actual_ce_pairs": terminal["actual_ce_pairs"],
        "hardware": terminal["hardware"],
        "elapsed_seconds": terminal["elapsed_seconds"],
        "matches_deployment_policy_weights": True,
        "variance_transfer_to_reserved_domain_established": False,
        "fresh_model_training_or_threshold_fit": False,
        "warning": "Planning only; Company variance need not transfer to Ko-StrategyQA.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.prepare:
        prepare()
    elif a.run:
        run()
    else:
        result = evaluate()
        if a.verify:
            if result != read(EXPORT):
                raise ValueError("precision replay mismatch")
            print("NC17 deployment/route/CE/gold/precision replay passed")
        else:
            write_new(EXPORT, result)
            print(json.dumps(result["planning"]))


if __name__ == "__main__":
    main()
