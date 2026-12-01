"""FC: frozen final comparison of fast, VAR-CE (family fusion) and global CE/fast fusion.

One cross-encoder pass over the fast head100 of each query yields both fused arms through
`var_components.component_rankings`, which is the code already used on internal dev. All
checkpoints are the frozen main-seed CUDA R2b/R3 weights, verified by SHA-256. Rankings
are written to disk before qrels are read. The test job (Company test447) requires an
explicit single-use flag and is refused in smoke mode; smoke runs on a validation subset.
See `docs/final_cuda_protocol.md`.
"""

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from temporalproof.data.domains import TRANSFER_DOMAINS, load_domain_records
from temporalproof.data.source import ARCHIVE_SHA256, DEFAULT_ARCHIVE, REVISION, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, build_groups, verify_split
from temporalproof.data.timelyqa import DatasetError, QueryRecord
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.category_slices import canonical_category, slices
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.evaluation.var_components import component_rankings
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities

STAGE = "FC"
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
PROTOCOL = Path("docs/final_cuda_protocol.md")
ARMS = ("e5_zero_shot_hybrid", "fast", "var_ce", "global_fused")
CONTRASTS = {
    "F1_fast_vs_zero_shot_hybrid": ("fast", "e5_zero_shot_hybrid"),
    "F2_var_ce_vs_fast": ("var_ce", "fast"),
    "F3_global_fused_vs_fast": ("global_fused", "fast"),
}
TEST_QUERIES, TEST_GROUPS = 447, 435


class FinalCudaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1729
    device: str = "cuda"
    r2b_run: str
    r3_run: str
    alpha: float = Field(0.25, ge=0, le=1)
    tau: float = Field(0.5, gt=0, le=1)
    head_depth: int = Field(100, ge=10)
    touch_top: int = Field(10, ge=1)
    min_family_size: int = Field(2, ge=2)
    bootstrap_samples: int = Field(2000, ge=100)
    family_alpha: float = Field(0.05, gt=0, lt=1)
    family_size: int = Field(3, ge=1)


def frozen_models(config: FinalCudaConfig, allow_smoke: bool) -> dict:
    r2b_dir, r3_dir = Path(config.r2b_run), Path(config.r3_run)
    r2b = json.loads((r2b_dir / "summary.json").read_text())
    r3 = json.loads((r3_dir / "summary.json").read_text())
    if r2b.get("stage") != "R2b" or r3.get("stage") != "R3":
        raise DatasetError("FC needs completed R2b and R3 runs")
    if not allow_smoke and (r2b.get("smoke") or r3.get("smoke")):
        raise DatasetError("FC refuses smoke inputs outside --smoke")
    candidates = r2b_dir / "candidates_e5_ft_hybrid.jsonl"
    if r3["first_stage"]["candidates_sha256"] != sha256_file(candidates):
        raise DatasetError("R3 was trained against different R2b candidates")
    r3_epoch = r3["selected_epoch"]
    return {
        "r2b": r2b,
        "r3": r3,
        "r2b_weights": r2b_dir / f"checkpoint_epoch{r2b['selected_epoch']}",
        "r2b_sha256": r2b["selected_checkpoint_sha256"],
        "r3_weights": r3_dir / f"checkpoint_epoch{r3_epoch}",
        "r3_sha256": next(e["checkpoint_sha256"] for e in r3["epochs"] if e["epoch"] == r3_epoch),
        "summary_sha256": {
            "r2b": sha256_file(r2b_dir / "summary.json"),
            "r3": sha256_file(r3_dir / "summary.json"),
        },
    }


def paired(candidate, control, labels, config: FinalCudaConfig) -> dict:
    delta = np.asarray(candidate) - np.asarray(control)
    level = 1 - config.family_alpha / config.family_size
    adjusted = grouped_interval_at(delta, labels, config.seed, config.bootstrap_samples, level)
    return {
        "candidate": float(np.mean(candidate)),
        "control": float(np.mean(control)),
        "delta": float(delta.mean()),
        "interval_95": grouped_interval_at(
            delta, labels, config.seed, config.bootstrap_samples, 0.95
        ),
        f"interval_{level:.4f}": adjusted,
        "confirmed": bool(adjusted[0] > 0),
        "gains_regressions_unchanged": [
            int((delta > 1e-12).sum()),
            int((delta < -1e-12).sum()),
            int((np.abs(delta) <= 1e-12).sum()),
        ],
    }


def rank_all(records, query_ids, models, config, note) -> tuple[dict, dict]:
    """Every arm's ranking for every query; no qrels are touched here."""
    from temporalproof.retrieval.portable_encoder import PortableE5
    from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

    r2b = models["r2b"]["config"]
    depth, offset = r2b["candidate_depth"], r2b["rrf_offset"]
    documents = sorted((d for r in records for d in r.docs_ko), key=lambda d: d.global_doc_id)
    doc_ids = np.array([d.global_doc_id for d in documents], dtype=np.int64)
    texts = {d.global_doc_id: d.text for d in documents}
    by_id = {r.index: r for r in records}
    timings: dict[str, float] = {}

    def ranked(scores: np.ndarray) -> list[Hit]:
        order = np.lexsort((doc_ids, -scores))[:depth]
        return [Hit(int(doc_ids[i]), float(scores[i])) for i in order]

    started = time.perf_counter()
    kiwi = TokenizedBM25(documents, KiwiTokenizer())
    lexical = {q: ranked(kiwi.scores(by_id[q].query_ko)) for q in query_ids}
    timings["kiwi_seconds"] = time.perf_counter() - started
    fused: dict[str, dict[int, list[int]]] = {}
    for name, weights in (("zero_shot", None), ("ft", models["r2b_weights"])):
        started = time.perf_counter()
        encoder = (
            PortableE5(weights, device=config.device, seed=config.seed)
            if weights
            else PortableE5(device=config.device, seed=config.seed)
        )
        if weights and encoder.weights_sha256 != models["r2b_sha256"]:
            raise DatasetError("R2b checkpoint checksum mismatch")
        corpus = encoder.encode(
            [d.text for d in documents],
            kind="passage",
            max_length=r2b["passage_inference_max_length"],
            batch_size=r2b["inference_batch_size"],
        )
        vectors = encoder.encode(
            [by_id[q].query_ko for q in query_ids],
            kind="query",
            max_length=r2b["query_max_length"],
            batch_size=r2b["inference_batch_size"],
        )
        fused[name] = {
            q: [h.doc_id for h in reciprocal_rank_fusion([lexical[q], ranked(row)], depth, offset)]
            for q, row in zip(query_ids, vectors @ corpus.T, strict=True)
        }
        encoder.release_cache()
        del encoder
        timings[f"e5_{name}_seconds"] = time.perf_counter() - started
        note(f"E5 {name}: {timings[f'e5_{name}_seconds']:.1f}s")

    model = PortableCrossEncoder(models["r3_weights"], device=config.device, seed=config.seed)
    if model.weights_sha256 != models["r3_sha256"]:
        raise DatasetError("R3 checkpoint checksum mismatch")
    r3 = models["r3"]["config"]
    rankings = {}
    started = time.perf_counter()
    for q in query_ids:
        head = fused["ft"][q][: config.head_depth]
        tail = fused["ft"][q][config.head_depth :]
        values, _ = model.score(
            by_id[q].query_ko,
            [texts[d] for d in head],
            max_length=r3["pair_max_length"],
            batch_size=r3["inference_batch_size"],
        )
        labels = families_from_pairs(
            len(head), pair_similarities([char_trigrams(texts[d]) for d in head]), config.tau
        )
        arms = component_rankings(
            head,
            labels,
            dict(zip(head, values.tolist(), strict=True)),
            alpha=config.alpha,
            touch_top=config.touch_top,
            min_size=config.min_family_size,
        )
        rankings[q] = {
            "e5_zero_shot_hybrid": fused["zero_shot"][q],
            "fast": fused["ft"][q],
            "var_ce": arms["family_fused"] + tail,
            "global_fused": arms["global_fused"] + tail,
        }
    timings["ce_head_seconds"] = time.perf_counter() - started
    model.release_cache()
    note(f"CE head{config.head_depth}: {timings['ce_head_seconds']:.1f}s")
    return rankings, timings


def score(records, query_ids, groups, rankings, config) -> tuple[dict, list[dict]]:
    by_id = {r.index: r for r in records}
    rows = []
    for q in query_ids:
        gold = set(by_id[q].gold_docs_final_global)
        row = {"query_id": q}
        for arm in ARMS:
            ranking = rankings[q][arm]
            row[arm] = {
                "ndcg_at_10": ndcg_at_k(ranking, gold, 10),
                "recall_at_10": recall_at_k(ranking, gold, 10),
                "recall_at_100": recall_at_k(ranking, gold, 100),
            }
        rows.append(row)
    labels = [groups[q] for q in query_ids]
    means = {
        arm: {m: float(np.mean([r[arm][m] for r in rows])) for m in rows[0][arm]} for arm in ARMS
    }
    contrasts = {
        name: paired(
            [r[a]["ndcg_at_10"] for r in rows], [r[b]["ndcg_at_10"] for r in rows], labels, config
        )
        for name, (a, b) in CONTRASTS.items()
    }
    categories = {r.index: canonical_category(r.category) for r in records}
    category = {
        name: slices(
            rows, categories, groups, a, b, "ndcg_at_10", config.seed, config.bootstrap_samples
        )
        for name, (a, b) in CONTRASTS.items()
    }
    return {
        "query_count": len(rows),
        "group_count": len(set(labels)),
        "means": means,
        "contrasts": contrasts,
        "category_slices_descriptive": category,
    }, rows


def job_inputs(job: str, archive: Path, split_path: Path):
    """Records, query IDs and bootstrap groups for one job."""
    if job in ("test", "validation"):
        split = SplitManifest.model_validate_json(split_path.read_text())
        if sha256_file(split_path) != SPLIT_SHA256:
            raise DatasetError("FC requires the frozen Company split")
        from temporalproof.data.source import load_archive_records

        records = load_archive_records(archive)
        verify_split(split, records, ARCHIVE_SHA256)
        groups = {q: f"{job}:{min(g)}" for g in split.groups[job] for q in g}
        ids = split.query_ids(job)
        if job == "test" and (len(ids), len(set(groups.values()))) != (TEST_QUERIES, TEST_GROUPS):
            raise DatasetError("unexpected test partition size")
        return records, ids, groups
    domain = job.removeprefix("transfer:")
    if domain not in TRANSFER_DOMAINS:
        raise DatasetError(f"unknown job {job}")
    records: list[QueryRecord] = load_domain_records(archive, domain)
    built, _ = build_groups(records)
    groups = {q: f"{domain}:{min(g)}" for g in built for q in g}
    return records, sorted(r.index for r in records), groups


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--job",
        required=True,
        choices=["test", "validation", *(f"transfer:{d}" for d in TRANSFER_DOMAINS)],
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--confirm-single-use",
        action="store_true",
        help="required for the single test447 evaluation",
    )
    parser.add_argument("--smoke", action="store_true", help="validation subset only")
    parser.add_argument("--smoke-r2b")
    parser.add_argument("--smoke-r3")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), help="smoke-only override")
    args = parser.parse_args(argv)
    config = FinalCudaConfig.model_validate_json(args.config.read_text())
    if args.job == "test":
        if args.smoke:
            parser.error("the test partition is never used in smoke mode")
        if not args.confirm_single_use:
            parser.error("test447 is single-use; pass --confirm-single-use deliberately")
    if not args.smoke and (args.device or args.smoke_r2b or args.smoke_r3):
        parser.error("overrides are only allowed with --smoke")
    if args.smoke:
        update = {
            k: v
            for k, v in (
                ("device", args.device),
                ("r2b_run", args.smoke_r2b),
                ("r3_run", args.smoke_r3),
            )
            if v
        }
        config = config.model_copy(update=update)
    if not args.smoke and not PROTOCOL.is_file():
        parser.error("the frozen FC protocol document is missing")
    models = frozen_models(config, allow_smoke=args.smoke)
    records, query_ids, groups = job_inputs(args.job, args.archive, args.split)
    if args.smoke:
        query_ids = query_ids[:20]
        keep = set(query_ids) | {r.index for r in sorted(records, key=lambda r: r.index)[:60]}
        records = [r for r in records if r.index in keep]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {args.job}: {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    note(f"{len(query_ids)} queries over {sum(len(r.docs_ko) for r in records)} passages")
    rankings, timings = rank_all(records, query_ids, models, config, note)
    predictions = args.output_dir / "predictions.jsonl"
    with predictions.open("x") as stream:
        for q in query_ids:
            stream.write(
                json.dumps({"query_id": q, **{a: rankings[q][a][:100] for a in ARMS}}) + "\n"
            )
    note("all rankings saved before reading qrels")
    result, rows = score(records, query_ids, groups, rankings, config)
    with (args.output_dir / "per_query.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "stage": STAGE,
        "job": args.job,
        "smoke": args.smoke,
        "primary": args.job == "test",
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "protocol_sha256": sha256_file(PROTOCOL) if PROTOCOL.is_file() else None,
        "models": {
            "r2b_checkpoint_sha256": models["r2b_sha256"],
            "r3_checkpoint_sha256": models["r3_sha256"],
            **{f"{k}_summary_sha256": v for k, v in models["summary_sha256"].items()},
        },
        "predictions_sha256": sha256_file(predictions),
        "timings": timings,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "result": result,
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    note(json.dumps({k: round(v["delta"], 6) for k, v in result["contrasts"].items()}))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
