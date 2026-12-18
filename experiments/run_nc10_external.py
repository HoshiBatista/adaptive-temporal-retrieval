"""New disclosed BM25S external variant, isolated bounded index build, CUDA neural arms."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("artifacts/nc10_external_v1")
RAW = Path("data/raw/tempo/1dba7027d0afa628993c6dd794e9b68c657a6fac")
PROTOCOL = Path("docs/nc10_protocol.md")
ENTRYPOINT = Path(__file__)
NAME = "nc10"
VARIANT = {"pair_truncation": "only_second"}


def tokenize(texts):
    import bm25s
    import Stemmer

    return bm25s.tokenize(
        texts,
        lower=True,
        stopwords="english",
        stemmer=Stemmer.Stemmer("english"),
        show_progress=False,
    )


def build(domain, pilot=False):
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (10 * 1024**3, 10 * 1024**3))
    import bm25s
    import numpy as np
    import pyarrow.parquet as pq

    started = time.monotonic()
    table = pq.ParquetFile(RAW / f"documents/{domain}.parquet")
    rows = []
    stride = max(1, table.metadata.num_rows // 10000) if pilot else 1
    offset = 0
    for batch in table.iter_batches(batch_size=2048):
        for r in batch.to_pylist():
            if offset % stride == 0:
                rows.append(r)
            offset += 1
    rows.sort(key=lambda r: r["id"])
    index = bm25s.BM25(k1=1.2, b=0.75, method="lucene")
    index.index(tokenize([r["content"] for r in rows]), show_progress=False)
    path = ROOT / "indexes" / (domain + ("_pilot" if pilot else "")) / "index"
    path.mkdir(parents=True, exist_ok=False)
    index.save(path, show_progress=False)
    import hashlib

    (path.parent / "verified.json").write_text(
        json.dumps(
            {
                "documents": len(rows),
                "files": {
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in path.iterdir()
                    if f.is_file()
                },
            },
            indent=2,
        )
        + "\n"
    )
    queries = pq.read_table(RAW / f"examples/{domain}.parquet", columns=["query"]).to_pylist()[:3]
    tick = time.monotonic()
    ids, scores = index.retrieve(
        tokenize([q["query"] for q in queries]),
        k=min(300, len(rows)),
        backend_selection="numpy",
        show_progress=False,
    )
    result = {
        "documents": len(rows),
        "build_seconds": tick - started,
        "three_query_seconds": time.monotonic() - tick,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "finite_scores": bool(np.isfinite(scores).all()),
        "no_relevance_metrics": True,
        "bm25s": bm25s.__version__,
        "recipe": "lucene k1=1.2,b=.75; english stopwords, English Snowball stemming",
    }
    (path.parent / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


class Sparse:
    def __init__(self, domain):
        import bm25s

        self.index = bm25s.BM25.load(
            ROOT / "indexes" / domain / "index", mmap=True, show_progress=False
        )

    def close(self):
        pass


def publish(path, title):
    staged = subprocess.check_output(["git", "diff", "--cached", "--name-only"], text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    if staged or branch != "main":
        raise ValueError("publication blocked by staging/branch changes")
    subprocess.run(["git", "add", "--", str(path)], check=True)
    files = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only"], text=True
    ).splitlines()
    if files != [str(path)]:
        raise ValueError("unexpected staged files; preserve user work")
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    subprocess.run(["git", "commit", "-m", title], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", choices=["history", "hsm", "politics"])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--domain", choices=["history", "hsm", "politics"])
    args = parser.parse_args()
    if args.build:
        build(args.build, args.pilot)
        return
    import run_nc9_external as old

    from temporalproof.evaluation.baseline import source_snapshot
    from temporalproof.retrieval.bm25 import Hit

    if args.domain:
        import hashlib

        import numpy as np

        import temporalproof.retrieval.portable_encoder as pe

        class CheckpointEncoder(pe.PortableE5):
            def encode(self, texts, *, kind, max_length=512, batch_size=64):
                cache = ROOT / "embedding_chunks" / args.domain
                cache.mkdir(parents=True, exist_ok=True)
                parts = []
                for start in range(0, len(texts), 4096):
                    chunk = texts[start : start + 4096]
                    identity = {
                        "input_sha256": hashlib.sha256(json.dumps(chunk).encode()).hexdigest(),
                        "weights": self.weights_sha256,
                        "max_length": max_length,
                        "batch_size": batch_size,
                    }
                    p = cache / f"{kind}_{self.weights_sha256[:12]}_{start}.npy"
                    meta = p.with_suffix(".json")
                    if p.exists() and meta.exists():
                        saved = json.loads(meta.read_text())
                        if saved["identity"] != identity or old.sha256_file(p) != saved["sha256"]:
                            raise ValueError("embedding cache drift")
                        value = np.load(p, allow_pickle=False)
                    else:
                        value = super().encode(
                            chunk, kind=kind, max_length=max_length, batch_size=batch_size
                        )
                        tmp = p.with_suffix(".tmp")
                        with tmp.open("wb") as stream:
                            np.save(stream, value)
                        tmp.replace(p)
                        meta.write_text(
                            json.dumps({"identity": identity, "sha256": old.sha256_file(p)})
                        )
                    parts.append(value)
                    print(f"{kind} encoded {start + len(chunk)}/{len(texts)}", flush=True)
                return np.concatenate(parts)

        pe.PortableE5 = CheckpointEncoder

        def builder(path, texts):
            if not (ROOT / "indexes" / args.domain / "index/params.index.json").exists():
                subprocess.run(
                    [sys.executable, str(ENTRYPOINT), "--build", args.domain],
                    check=True,
                    timeout=600,
                )
            verified = json.loads((ROOT / "indexes" / args.domain / "verified.json").read_text())
            if verified["documents"] != len(texts):
                raise ValueError("index corpus size mismatch")
            for name, digest in verified["files"].items():
                if old.sha256_file(ROOT / "indexes" / args.domain / "index" / name) != digest:
                    raise ValueError("index cache drift")
            return Sparse(args.domain)

        def search(db, query, size, k=300):
            import bm25s
            import numpy as np
            import Stemmer

            terms = bm25s.tokenize(
                [query],
                lower=True,
                stopwords="english",
                stemmer=Stemmer.Stemmer("english"),
                return_ids=False,
                show_progress=False,
            )[0]
            import hashlib

            key = hashlib.sha256(query.encode()).hexdigest()
            cache = ROOT / "indexes" / args.domain / "queries.jsonl"
            if cache.exists():
                for line in cache.read_text().splitlines():
                    row = json.loads(line)
                    if row["query_sha256"] == key:
                        return [Hit(d, s) for d, s in row["hits"]]
            scores = db.index.get_scores(terms)
            order = np.lexsort((np.arange(size), -scores))[:k]
            hits = [Hit(int(i), float(scores[i])) for i in order]
            with cache.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "query_sha256": __import__("hashlib")
                            .sha256(query.encode())
                            .hexdigest(),
                            "hits": [[h.doc_id, h.score] for h in hits],
                        }
                    )
                    + "\n"
                )
            print("sparse query complete", flush=True)
            return hits

        old.ROOT = ROOT
        old.build_sparse = builder
        old.sparse_search = search
        old.domain_job(args.domain)
        summary_path = ROOT / args.domain / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["unused_sqlite_runtime_version"] = summary.pop("sqlite_version")
        summary["sparse_backend"] = "bm25s0.3.17 lucene, English stopwords/Snowball"
        summary["index_manifest_sha256"] = old.sha256_file(
            ROOT / "indexes" / args.domain / "verified.json"
        )
        summary["variant"] = VARIANT
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        return
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "status.json").exists() and not args.resume:
        raise ValueError("attempt exists; review before resuming")
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit before launch")
    old.prepare()
    for name in ("router.json", "final_model_manifest.json"):
        shutil.copyfile(old.ROOT / name, ROOT / name)
    status = {
        "state": "running",
        "jobs": [],
        "scope": f"{NAME} BM25S variant; not original NC9 confirmation",
        "source_commit": source["git_commit"],
    }

    def save():
        p = ROOT / "status.tmp"
        p.write_text(json.dumps(status, indent=2) + "\n")
        p.replace(ROOT / "status.json")

    hashes = {
        str(p): old.sha256_file(p)
        for p in (
            Path(__file__),
            ENTRYPOINT,
            PROTOCOL,
            Path(old.__file__),
            Path("experiments/nc9_external_support.py"),
        )
    }
    frozen_path = ROOT / "frozen_inputs.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if (
            frozen["hashes"] != hashes
            or frozen["source"]["source_snapshot_sha256"] != source["source_snapshot_sha256"]
        ):
            raise ValueError("frozen resume inputs differ")
        source = frozen["source"]
        status["source_commit"] = source["git_commit"]
    else:
        frozen_path.write_text(json.dumps({"source": source, "hashes": hashes}, indent=2) + "\n")
    save()
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    try:
        for domain in ("history", "hsm", "politics"):
            if any(old.sha256_file(Path(p)) != h for p, h in hashes.items()):
                raise ValueError("new execution inputs changed")
            if (
                source_snapshot(Path.cwd())["source_snapshot_sha256"]
                != source["source_snapshot_sha256"]
            ):
                raise ValueError("core source drift")
            status["current_domain"] = domain
            save()
            if (ROOT / domain / "summary.json").exists():
                summary = json.loads((ROOT / domain / "summary.json").read_text())
                for name, digest in summary["hashes"].items():
                    if old.sha256_file(ROOT / domain / name) != digest:
                        raise ValueError("completed domain drift")
                status["jobs"].append(domain)
                save()
                continue
            if (ROOT / domain).exists():
                (ROOT / domain).rename(ROOT / f"{domain}_partial_{time.time_ns()}")
            with (ROOT / f"{domain}.log").open("a") as log:
                subprocess.run(
                    [sys.executable, "-u", str(ENTRYPOINT), "--domain", domain],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=3600,
                )
            status["jobs"].append(domain)
            save()
            rows = old.old.nf.read_rows(ROOT / domain / "outcomes.jsonl")
            summary = json.loads((ROOT / domain / "summary.json").read_text())
            export = Path(f"experiments/results/{NAME}_external_{domain}_v1.json")
            export.write_text(
                json.dumps(
                    {
                        "scope": "descriptive domain; primary family pooled after all domains",
                        "domain": domain,
                        "queries": len(rows),
                        "summary_sha256": old.sha256_file(ROOT / domain / "summary.json"),
                        "durations": summary["durations"],
                        "means": {
                            m: float(sum(r["quality"][m]["ndcg_at_10"] for r in rows) / len(rows))
                            for m in rows[0]["quality"]
                        },
                    },
                    indent=2,
                )
                + "\n"
            )
            publish(export, f"Record completed {NAME.upper()} external {domain} results")
        old.ROOT = ROOT
        old.EXPORT = ROOT / "aggregate.json"
        old.aggregate(json.loads(old.PLAN.read_text()), source)
        result = json.loads(old.EXPORT.read_text())
        result.update(
            stage=f"{NAME.upper()}_EXTERNAL_BM25S",
            original_NC9_protocol_reproduction=False,
            backend="bm25s0.3.17 lucene, English stopwords/Snowball",
            protocol_sha256=old.sha256_file(PROTOCOL),
            variant=VARIANT,
        )
        Path(f"experiments/results/{NAME}_external_v1.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        publish(
            Path(f"experiments/results/{NAME}_external_v1.json"),
            f"Record pooled {NAME.upper()} external evaluation",
        )
        status["state"] = "finished"
        save()
    except BaseException as e:
        status.update(state="failed", error=type(e).__name__)
        save()
        raise


if __name__ == "__main__":
    main()
