"""Token and route parity for raw pilot query whitespace versus HTTP stripping."""

import argparse
import json
from pathlib import Path

import numpy as np
import run_nc17_precision as pilot

from temporalproof.data.source import sha256_file
from temporalproof.retrieval.encoder import DEFAULT_MODEL
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer
from temporalproof.retrieval.reranker import MINILM
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.features import extract_features
from temporalproof.service.engine import ranked

EXPORT = Path("experiments/results/nc17_input_canonicalization_v1.json")


def inspect():
    from transformers import AutoTokenizer

    plan = pilot.read(pilot.PLAN)
    pilot.check(plan)
    _, queries = pilot.projected_inputs(set(plan["ids"]))
    docs = pilot.documents()
    e5 = AutoTokenizer.from_pretrained(
        DEFAULT_MODEL, local_files_only=True, trust_remote_code=False
    )
    ce = AutoTokenizer.from_pretrained(
        MINILM.directory, local_files_only=True, trust_remote_code=False
    )
    kiwi = KiwiTokenizer()
    corpus = np.load(plan["cache"], mmap_mode="r")
    vectors = np.load(pilot.ROOT / "queries.npy")
    lexical = {
        r["query_id"]: r["hits"]
        for r in pilot.rows(Path("artifacts/router_nested_cuda_v1/prepare/lexical.jsonl"))
    }
    deployment = pilot.FrozenPipeline.model_validate_json(pilot.PIPELINE.read_text())
    router = pilot.FrozenRouter(deployment.policy, sha256_file(pilot.PIPELINE))
    checked = []
    for i, r in enumerate(pilot.rows(pilot.ROOT / "traces.jsonl")):
        q = r["query_id"]
        text = queries[q]
        stripped = text.strip()
        if text == stripped:
            continue
        head = r["rankings"]["fast"][:100]
        passages = [docs[d].text for d in head]
        pair_args = {"padding": True, "truncation": "longest_first", "max_length": 384}
        sparse = [pilot.Hit(int(d), s) for d, s in lexical[q]]
        dense = ranked(corpus @ vectors[i], np.array(list(docs), dtype=np.int64), 300)
        hybrid = pilot.reciprocal_rank_fusion([sparse, dense], 300, 60)
        features = feature_row(
            extract_features(stripped, None, sparse, dense, hybrid, docs),
            version_features(stripped, [docs[d].text for d in head[:10]]),
        )
        route = router.decide("adaptive", stripped, features)
        checked.append(
            {
                "query_id": q,
                "lexical_tokens_equal": kiwi(text) == kiwi(stripped),
                "encoder_tokens_equal": e5("query: " + text, truncation=True, max_length=128)
                == e5("query: " + stripped, truncation=True, max_length=128),
                "all_100_pair_tokens_equal": ce([text] * 100, passages, **pair_args)
                == ce([stripped] * 100, passages, **pair_args),
                "router_decision_equal": route["deep"] == r["route"]["deep"],
                "raw_route_score": r["route"]["score"],
                "stripped_route_score": route["score"],
            }
        )
    equal = all(
        all(
            r[k]
            for k in (
                "lexical_tokens_equal",
                "encoder_tokens_equal",
                "all_100_pair_tokens_equal",
                "router_decision_equal",
            )
        )
        for r in checked
    )
    return {
        "changed_queries": checked,
        "unchanged_queries": len(queries) - len(checked),
        "quality_and_planning_unchanged_under_http_stripping": equal,
        "corrected_measurement_required": not equal,
        "new_model_inference": False,
        "scope": "post-pilot functional tokenizer/decision parity; no threshold tuning",
        "script_sha256": sha256_file(Path(__file__)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = inspect()
    if a.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("canonicalization replay mismatch")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
