"""Build a `SearchEngine` from local data and frozen checkpoints.

Heavy imports (torch, transformers, kiwipiepy) happen here only. Each component degrades
gracefully: without the R2b run the service offers lexical search only, without the R3 run
it offers the fast path but no cross-encoder arms. Corpus embeddings are cached on disk,
keyed by domain, checkpoint hash and corpus hash, so restarts skip re-encoding.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from temporalproof.data.domains import load_domain_records
from temporalproof.data.source import load_archive_records, sha256_file
from temporalproof.data.splits import SplitManifest
from temporalproof.data.timelyqa import QueryRecord
from temporalproof.service.engine import DomainIndex, EngineConfig, Passage, Query, SearchEngine
from temporalproof.service.settings import COMPANY, ServiceSettings

log = logging.getLogger("temporalproof.service")
Progress = Callable[[str], None]


def domain_records(settings: ServiceSettings, domain: str) -> tuple[list[QueryRecord], dict]:
    """Records plus a partition per query; Company test queries are marked for exclusion."""
    if domain != COMPANY:
        records = load_domain_records(settings.archive, domain)
        return records, {r.index: "transfer" for r in records}
    records = load_archive_records(settings.archive)
    split = SplitManifest.model_validate_json(settings.split.read_text())
    partition = {q: p for p in ("train", "validation", "test") for q in split.query_ids(p)}
    return records, partition


def build_index(records, partition, lexical_factory, vectors_for, name: str) -> DomainIndex:
    documents = {doc.global_doc_id: doc for record in records for doc in record.docs_ko}
    passages = {
        d: Passage(d, doc.text, doc.title, doc.doc_insert_time) for d, doc in documents.items()
    }
    queries = {
        r.index: Query(
            r.index, r.query_ko, r.category, frozenset(r.gold_docs_final_global), partition[r.index]
        )
        for r in records
        if partition[r.index] != "test"
    }
    ordered = [passages[d] for d in sorted(passages)]
    lexical = lexical_factory([documents[d] for d in sorted(documents)])
    return DomainIndex(name, passages, queries, lexical, vectors_for(name, ordered))


def corpus_digest(passages: list[Passage]) -> str:
    digest = hashlib.sha256()
    for p in passages:
        digest.update(f"{p.doc_id}\0{p.text}\0".encode())
    return digest.hexdigest()[:16]


class _Encoder:
    def __init__(self, run: Path | None, device: str, deployment=None) -> None:
        from temporalproof.retrieval.portable_encoder import PortableE5

        if deployment is None:
            summary = json.loads((run / "summary.json").read_text())
            self.config = summary["config"]
            self.weights_sha256 = summary["selected_checkpoint_sha256"]
            checkpoint = run / f"checkpoint_epoch{summary['selected_epoch']}"
        else:
            self.config = {
                "candidate_depth": deployment.candidate_depth,
                "rrf_offset": deployment.rrf_offset,
                "query_max_length": deployment.query_tokens,
                "passage_inference_max_length": deployment.passage_tokens,
                "inference_batch_size": deployment.batch_size,
            }
            self.weights_sha256 = deployment.encoder_sha256
            checkpoint = deployment.encoder_checkpoint
        self.model = PortableE5(checkpoint, device=device)
        if self.model.weights_sha256 != self.weights_sha256:
            raise ValueError("R2b checkpoint checksum mismatch")

    def encode_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            [text], kind="query", max_length=self.config["query_max_length"], batch_size=1
        )[0]

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            kind="passage",
            max_length=self.config["passage_inference_max_length"],
            batch_size=self.config["inference_batch_size"],
        )


class _Reranker:
    def __init__(self, run: Path | None, device: str, deployment=None) -> None:
        from temporalproof.retrieval.portable_reranker import PortableCrossEncoder

        if deployment is None:
            summary = json.loads((run / "summary.json").read_text())
            epoch = summary["selected_epoch"]
            self.config = summary["config"]
            self.weights_sha256 = next(
                e["checkpoint_sha256"] for e in summary["epochs"] if e["epoch"] == epoch
            )
            checkpoint = run / f"checkpoint_epoch{epoch}"
        else:
            self.config = {
                "pair_max_length": deployment.pair_tokens,
                "inference_batch_size": deployment.batch_size,
            }
            self.weights_sha256 = deployment.reranker_sha256
            checkpoint = deployment.reranker_checkpoint
        self.model = PortableCrossEncoder(checkpoint, device=device)
        if self.model.weights_sha256 != self.weights_sha256:
            raise ValueError("R3 checkpoint checksum mismatch")
        if deployment is not None:
            from temporalproof.retrieval.pair_tokenizer import LongestFirstPairTokenizer

            self.model.tokenizer = LongestFirstPairTokenizer(self.model.tokenizer)

    def score(self, query: str, passages) -> np.ndarray:
        values, _ = self.model.score(
            query,
            list(passages),
            max_length=self.config["pair_max_length"],
            batch_size=self.config["inference_batch_size"],
        )
        return values


def lexical_factory():
    from temporalproof.retrieval.korean_bm25 import KiwiTokenizer, TokenizedBM25

    try:  # bit-identical Rust scorer when the optional extension is installed
        import temporalproof_bm25  # noqa: F401

        from temporalproof.retrieval.rust_bm25 import RustTokenizedBM25 as backend
    except ImportError:
        backend = TokenizedBM25
    tokenizer = KiwiTokenizer()
    return backend, lambda ordered: backend(ordered, tokenizer)


def load_engine(settings: ServiceSettings, progress: Progress = log.info) -> SearchEngine:
    from temporalproof.service.deployment import FrozenPipeline, FrozenRouter

    deployment = None
    if settings.pipeline_manifest is not None:
        deployment = FrozenPipeline.model_validate_json(settings.pipeline_manifest.read_text())
        if (
            sha256_file(settings.archive) != deployment.archive_sha256
            or sha256_file(settings.split) != deployment.split_sha256
        ):
            raise ValueError("frozen deployment dataset/split mismatch")
    backend, make_lexical = lexical_factory()
    info = {"lexical": f"Kiwi BM25 ({'Rust' if 'Rust' in backend.__name__ else 'Python'})"}
    encoder = reranker = None
    config = EngineConfig()
    if deployment is not None or (
        settings.r2b_run and (settings.r2b_run / "summary.json").is_file()
    ):
        progress("loading fine-tuned E5 (R2b)")
        encoder = _Encoder(settings.r2b_run, settings.device, deployment)
        config = EngineConfig(
            depth=encoder.config["candidate_depth"], rrf_offset=encoder.config["rrf_offset"]
        )
        info["encoder"] = f"multilingual-e5-small + R2b ({encoder.weights_sha256[:12]})"
    else:
        progress("R2b run not found: lexical search only")
    if encoder and (
        deployment is not None or (settings.r3_run and (settings.r3_run / "summary.json").is_file())
    ):
        progress("loading fine-tuned cross-encoder (R3)")
        reranker = _Reranker(settings.r3_run, settings.device, deployment)
        info["reranker"] = f"mMARCO MiniLM + R3 ({reranker.weights_sha256[:12]})"

    def vectors_for(domain: str, ordered: list[Passage]) -> np.ndarray | None:
        if encoder is None:
            return None
        key = f"{domain}-{encoder.weights_sha256[:16]}-{corpus_digest(ordered)}.npy"
        path = settings.cache_dir / key
        if path.is_file():
            progress(f"{domain}: corpus vectors from cache")
            return np.load(path)
        progress(f"{domain}: encoding {len(ordered)} passages (cached afterwards)")
        vectors = encoder.encode_passages([p.text for p in ordered])
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vectors)
        tmp.replace(path)
        return vectors

    domains = {}
    for domain in settings.domains:
        progress(f"{domain}: loading records and building the lexical index")
        records, partition = domain_records(settings, domain)
        domains[domain] = build_index(records, partition, make_lexical, vectors_for, domain)
    progress("ready")
    router = None
    if deployment is not None:
        config = EngineConfig(
            depth=deployment.candidate_depth,
            head_depth=deployment.head_depth,
            rrf_offset=deployment.rrf_offset,
            alpha=deployment.alpha,
        )
        identity = sha256_file(settings.pipeline_manifest)
        router = FrozenRouter(deployment.policy, identity)
        info["router"] = f"frozen Company-only Ridge ({identity[:12]})"
    return SearchEngine(
        domains, encoder=encoder, reranker=reranker, config=config, model_info=info, router=router
    )
