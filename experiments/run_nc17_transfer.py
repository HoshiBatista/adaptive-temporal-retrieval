"""Frozen zero/tuned E5 transfer on full paired Ko-StrategyQA dev corpora."""

import argparse
import gc
import json
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import nc17_transfer_data as data
import numpy as np
from run_nc16_candidates import read, rows, write_new

from temporalproof.data.source import sha256_file
from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.dense_finetune import dense_rankings
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.encoder import DEFAULT_MODEL
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25

ROOT = Path("artifacts/nc17_transfer_v1")
PLAN = Path("configs/experiments/nc17_transfer_v1.json")
PROTOCOL = Path("docs/nc17_transfer_protocol.md")
EXPORT = Path("experiments/results/nc17_transfer_v1.json")


def prepare():
    audit = read(data.AUDIT)
    if data.inspect() != audit:
        raise ValueError("paired source audit drift")
    models = {
        "zero": str(DEFAULT_MODEL),
        "tuned": "artifacts/router_nested_cuda_v1/inner0/r2b_checkpoint",
    }
    files = [
        Path(__file__).relative_to(Path.cwd()),
        Path("experiments/nc17_transfer_data.py"),
        Path("experiments/run_nc16_candidates.py"),
        PROTOCOL,
        data.AUDIT,
    ]
    for path in models.values():
        files += [Path(path) / "model.safetensors", Path(path) / "config.json"]
    write_new(
        PLAN,
        {
            "queries": audit["queries"],
            "group_of": audit["group_of"],
            "groups": audit["groups"],
            "models": models,
            "hashes": audit["input_sha256"] | {str(p): sha256_file(p) for p in files},
            "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
            "corpus_each_language": audit["corpus_each_language"],
            "max_seconds": 1200,
            "seed": 1729,
            "primary_family_size": 3,
            "language_order": ["ko", "en"],
            "notes": "Fixed full dev; paired translations; no fitting or native-validity/NI claim",
        },
    )
    print("NC17 paired transfer plan prepared")


def check_inputs(plan):
    for name, digest in plan["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError(f"frozen input drift: {name}")
    if source_snapshot(Path.cwd())["source_snapshot_sha256"] != plan["source_snapshot_sha256"]:
        raise ValueError("core numerical/retrieval source drift")


def run():
    import torch

    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.retrieval.portable_encoder import PortableE5

    class BoundedE5(PortableE5):
        def embed(self, *args, **kwargs):
            value = super().embed(*args, **kwargs)
            self.torch.cuda.empty_cache()
            return value

    plan = read(PLAN)
    check_inputs(plan)
    if (
        ROOT.exists()
        or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    ):
        raise ValueError("new root and clean committed source required")
    ROOT.mkdir()
    started = time.monotonic()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write_new(
        ROOT / "execution.json",
        {
            "commit": commit,
            "plan_sha256": sha256_file(PLAN),
            "started_utc": datetime.now(UTC).isoformat(),
        },
    )

    def stop(signum, frame):
        raise KeyboardInterrupt("no automatic continuation")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def check_time():
        if time.monotonic() - started > plan["max_seconds"]:
            raise TimeoutError("bounded transfer job exceeded cap")

    try:
        corpus, queries = data.inputs()
        names = sorted(corpus["ko"])
        write_new(ROOT / "document_ids.json", names)
        texts = {
            lang: [
                (corpus[lang][d]["title"] + " " + corpus[lang][d]["text"]).strip() for d in names
            ]
            for lang in plan["language_order"]
        }
        lexical = {}
        for lang in plan["language_order"]:
            tokenizer = KiwiTokenizer()
            index = TokenizedBM25(
                [Document(global_doc_id=i, text=t) for i, t in enumerate(texts[lang])], tokenizer
            )
            lexical[lang] = [
                [h.doc_id for h in index.search(queries[lang][q], 300)] for q in plan["queries"]
            ]
            write_new(ROOT / f"lexical_{lang}.json", lexical[lang])
            del index, tokenizer
            gc.collect()
            check_time()
            print(
                json.dumps(
                    {"lexical_finished": lang, "elapsed_seconds": time.monotonic() - started}
                ),
                flush=True,
            )
        profiles = {}
        for arm, weights in plan["models"].items():
            model = BoundedE5(Path(weights), device="cuda", seed=1729)
            for lang in plan["language_order"]:
                check_time()
                tick = time.monotonic()
                vectors = model.encode(texts[lang], kind="passage", max_length=512, batch_size=64)
                qvectors = model.encode(
                    [queries[lang][q] for q in plan["queries"]],
                    kind="query",
                    max_length=128,
                    batch_size=64,
                )
                np.save(ROOT / f"{arm}_{lang}_corpus.npy", vectors)
                np.save(ROOT / f"{arm}_{lang}_queries.npy", qvectors)
                semantic = dense_rankings(
                    qvectors, vectors, np.arange(len(names), dtype=np.int64), 300
                )
                with (ROOT / f"{arm}_{lang}_rankings.jsonl").open("x") as stream:
                    for q, sparse, dense in zip(
                        plan["queries"], lexical[lang], semantic, strict=True
                    ):
                        hybrid = reciprocal_rank_fusion(
                            [[Hit(d, 0) for d in sparse], dense], 100, 60
                        )
                        stream.write(
                            json.dumps(
                                {
                                    "query_id": q,
                                    "dense": [h.doc_id for h in dense],
                                    "hybrid": [h.doc_id for h in hybrid],
                                }
                            )
                            + "\n"
                        )
                profiles[f"{arm}_{lang}"] = device_profile(torch, "cuda") | {
                    "seconds": time.monotonic() - tick
                }
                del vectors, qvectors, semantic
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    json.dumps(
                        {
                            "arm_finished": f"{arm}_{lang}",
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        check_time()
        check_inputs(plan)
        write_new(
            ROOT / "terminal.json",
            {
                "state": "finished",
                "commit": commit,
                "elapsed_seconds": time.monotonic() - started,
                "profiles": profiles,
                "hashes": {p.name: sha256_file(p) for p in ROOT.iterdir() if p.is_file()},
                "dev_gold_metrics_opened_during_inference": False,
            },
        )
    except BaseException as exc:
        write_new(ROOT / "failed.json", {"state": "failed", "exception_type": type(exc).__name__})
        raise


def evaluate():
    plan, terminal = read(PLAN), read(ROOT / "terminal.json")
    check_inputs(plan)
    if terminal["state"] != "finished" or read(ROOT / "execution.json")[
        "plan_sha256"
    ] != sha256_file(PLAN):
        raise ValueError("complete unchanged execution required")
    for name, digest in terminal["hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("trace or embedding hash drift")
    lookup = {d: i for i, d in enumerate(read(ROOT / "document_ids.json"))}
    gold = {q: set() for q in plan["queries"]}
    for row in rows(data.RAW / "qrels/dev.jsonl"):
        gold[row["query-id"]].add(lookup[row["corpus-id"]])
    measured, means = {}, {}
    for lang in plan["language_order"]:
        lexical = read(ROOT / f"lexical_{lang}.json")
        for arm in plan["models"]:
            vectors = np.load(ROOT / f"{arm}_{lang}_corpus.npy", allow_pickle=False)
            qvectors = np.load(ROOT / f"{arm}_{lang}_queries.npy", allow_pickle=False)
            if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                raise ValueError("invalid normalized embeddings")
            dense_rows = dense_rankings(
                qvectors, vectors, np.arange(len(lookup), dtype=np.int64), 300
            )
            stored = rows(ROOT / f"{arm}_{lang}_rankings.jsonl")
            if [r["query_id"] for r in stored] != plan["queries"]:
                raise ValueError("query coverage differs")
            values = {method: [] for method in ("dense", "hybrid", "bm25")}
            for r, dense, sparse in zip(stored, dense_rows, lexical, strict=True):
                if r["dense"] != [h.doc_id for h in dense] or r["hybrid"] != [
                    h.doc_id
                    for h in reciprocal_rank_fusion([[Hit(d, 0) for d in sparse], dense], 100, 60)
                ]:
                    raise ValueError("embedding/fusion replay mismatch")
                for method, ranking in (
                    ("dense", r["dense"]),
                    ("hybrid", r["hybrid"]),
                    ("bm25", sparse),
                ):
                    g = gold[r["query_id"]]
                    values[method].append(
                        {
                            "ndcg_at_10": ndcg_at_k(ranking, g, 10),
                            "recall_at_10": recall_at_k(ranking, g, 10),
                            "recall_at_100": recall_at_k(ranking, g, 100),
                        }
                    )
            measured[lang, arm] = values
            means[f"{lang}_{arm}"] = {
                m: {k: float(np.mean([r[k] for r in vals])) for k in vals[0]}
                for m, vals in values.items()
            }
            del vectors, qvectors, dense_rows
    group = [plan["group_of"][q] for q in plan["queries"]]
    delta = {
        lang: np.array([r["ndcg_at_10"] for r in measured[lang, "tuned"]["hybrid"]])
        - np.array([r["ndcg_at_10"] for r in measured[lang, "zero"]["hybrid"]])
        for lang in ("ko", "en")
    }
    contrasts = {}
    for name, v in {
        "ko_tuning": delta["ko"],
        "en_tuning": delta["en"],
        "paired_language_interaction": delta["ko"] - delta["en"],
    }.items():
        contrasts[name] = {
            "delta": float(v.mean()),
            "interval_983333": grouped_interval_at(v, group, 1729, 2000, 1 - 0.05 / 3),
            "gains_losses_ties": [
                int((v > 1e-12).sum()),
                int((v < -1e-12).sum()),
                int((abs(v) <= 1e-12).sum()),
            ],
        }
    return {
        "scope": "New-to-project fixed paired dev, not contamination-free/native-validity/NI proof",
        "source_commit": terminal["commit"],
        "plan_sha256": sha256_file(PLAN),
        "terminal_sha256": sha256_file(ROOT / "terminal.json"),
        "queries": len(plan["queries"]),
        "groups": len(set(group)),
        "primary_family": contrasts,
        "means": means,
        "profiles": terminal["profiles"],
        "elapsed_seconds": terminal["elapsed_seconds"],
        "fresh_model_training": False,
        "official_mteb_reproduction": False,
        "warning": "Translation artifacts remain; no full causal isolation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.run:
        run()
    else:
        result = evaluate()
        if args.verify:
            if result != read(EXPORT):
                raise ValueError("paired transfer replay mismatch")
            print("NC17 paired embeddings/ranks/gold/group-CI replay passed")
        else:
            write_new(EXPORT, result)
            print(json.dumps(result["primary_family"]))


if __name__ == "__main__":
    main()
