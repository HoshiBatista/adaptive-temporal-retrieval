"""ERR: deterministic selection of illustrative validation queries for the thesis error analysis.

Selection uses only committed-protocol per-query metrics of runs already reported
(R2b validation, VAR-CE validation v2); ties break by the smaller query ID:

- r2b_gain:      largest e5_ft_hybrid − e5_zero_shot_hybrid nDCG@10 among
                 "Policies with multiple versions" questions;
- r2b_loss:      most negative e5_ft_hybrid − e5_zero_shot_hybrid;
- var_gain:      largest var_ce − fast;
- var_loss:      most negative var_ce − fast;
- miss:          the smallest-ID query with no positive in the fast top-100.

Rankings for these queries are rebuilt with the same frozen Mac checkpoints (zero-shot E5,
R2b E5, R3 CE) through the service engine, whose outputs match the research runs
(`service_benchmark_v1.json`). Output: IDs, categories, gold ranks and metrics only; no
benchmark text. `--show` prints texts to the console for manual paraphrasing.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion

R2B = Path("artifacts/r2b/full_v3/validation_per_query.jsonl")
VAR = Path("artifacts/var_ce/validation_v2/per_query.jsonl")
MULTI = "Policies with multiple versions"


def rows(path: Path) -> dict[int, dict]:
    return {r["query_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def pick(candidates, key) -> int:
    return min(candidates, key=lambda q: (key(q), q))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--show", action="store_true", help="print texts (never committed)")
    args = parser.parse_args()

    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE)}
    validation = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text()).query_ids(
        "validation"
    )
    r2b, var = rows(R2B), rows(VAR)

    def d_r2b(q):
        return r2b[q]["e5_ft_hybrid"]["ndcg_at_10"] - r2b[q]["e5_zero_shot_hybrid"]["ndcg_at_10"]

    def d_var(q):
        return var[q]["var_ce_a0.25"]["ndcg_at_10"] - var[q]["fast"]["ndcg_at_10"]

    from temporalproof.service.loader import load_engine
    from temporalproof.service.settings import ServiceSettings

    engine = load_engine(ServiceSettings(device=args.device), lambda m: print("engine:", m))
    index = engine.domains["company_policies"]
    fast_head = {
        q: engine.search("company_policies", records[q].query_ko, ["fast"]).rankings["fast"]
        for q in validation
    }
    chosen = {
        "r2b_gain": pick(
            [q for q in validation if records[q].category == MULTI], lambda q: -d_r2b(q)
        ),
        "r2b_loss": pick(validation, d_r2b),
        "var_gain": pick(validation, lambda q: -d_var(q)),
        "var_loss": pick(validation, d_var),
        "miss": min(
            q
            for q in validation
            if not set(records[q].gold_docs_final_global) & set(fast_head[q][:100])
        ),
    }

    from temporalproof.retrieval.portable_encoder import PortableE5

    zero_shot = PortableE5(device=args.device)
    ordered = [index.passages[d].text for d in index.doc_ids]
    corpus = zero_shot.encode(ordered, kind="passage", max_length=512, batch_size=64)

    out = {"stage": "ERR", "selection": __doc__.split("\n\n")[1], "examples": {}}
    for role, q in chosen.items():
        record = records[q]
        gold = set(record.gold_docs_final_global)
        searched = engine.search(
            "company_policies", record.query_ko, ["lexical", "fast", "var_ce"], query_id=q
        )
        query_vec = zero_shot.encode([record.query_ko], kind="query", max_length=128)[0]
        dense = corpus @ query_vec
        order = np.lexsort((index.doc_ids, -dense))[:300]
        lexical = [Hit(d, 0.0) for d in searched.rankings["lexical"]]
        zs = [
            h.doc_id
            for h in reciprocal_rank_fusion(
                [lexical, [Hit(int(index.doc_ids[i]), float(dense[i])) for i in order]], 300
            )
        ]
        rankings = {"zero_shot_hybrid": zs, **searched.rankings}

        def gold_rank(ranking, gold=gold):
            hits = [i + 1 for i, d in enumerate(ranking) if d in gold]
            return hits[0] if hits else None

        out["examples"][role] = {
            "query_id": q,
            "category": record.category,
            "gold": sorted(gold),
            "gold_rank": {m: gold_rank(r) for m, r in rankings.items()},
            "top3": {m: r[:3] for m, r in rankings.items()},
            "family_of_gold": [searched.family_of.get(d) for d in sorted(gold)],
            "ndcg_at_10": {
                "zero_shot_hybrid": r2b[q]["e5_zero_shot_hybrid"]["ndcg_at_10"],
                "fast": var[q]["fast"]["ndcg_at_10"],
                "var_ce": var[q]["var_ce_a0.25"]["ndcg_at_10"],
            },
        }
        if args.show:
            print(f"\n===== {role} q{q} [{record.category}] gold={sorted(gold)}")
            print("QUERY:", record.query_ko)
            print("ANSWER:", record.answer[:200])
            for d in sorted(gold):
                print(f"GOLD {d}:", index.passages[d].text[:400])
            for m in ("zero_shot_hybrid", "fast", "var_ce"):
                for d in rankings[m][:2]:
                    if d not in gold:
                        print(f"{m} top {d}:", index.passages[d].text[:400])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                k: {"q": v["query_id"], "gold_rank": v["gold_rank"]}
                for k, v in out["examples"].items()
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
