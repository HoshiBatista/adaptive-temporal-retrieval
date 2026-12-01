"""As-of search over knowledge-base passages.

Temporal filtering happens before ranking: only passages of revisions in force on `as_of`
(default: today) are candidates, plus revisions with unknown applicability when the caller
asks for them; those are labelled `unknown`, never presented as current. Ranking is BM25
over a Unicode word tokenizer, fused by RRF with the E5 encoder when the research engine
has one loaded. The in-memory index is rebuilt lazily after each write (`generation`).
"""

import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from temporalproof.data.timelyqa import Document
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.korean_bm25 import TokenizedBM25
from temporalproof.service.kb.models import DocumentRow, VersionRow
from temporalproof.service.kb.repository import revisions
from temporalproof.temporal.validity import Interval, Status, intervals, status_at

WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in WORD.findall(text)]


@dataclass(frozen=True)
class Candidate:
    passage_id: int
    text: str
    document_id: int
    title: str
    version_id: int
    version_number: int
    versions_total: int
    interval: Interval


@dataclass(frozen=True)
class KbHit:
    candidate: Candidate
    status: Status
    score: float


class KbSearch:
    def __init__(self, encoder_provider: Callable[[], object | None] = lambda: None) -> None:
        self._encoder_provider = encoder_provider
        self._lock = threading.Lock()
        self._generation = -1
        self._candidates: list[Candidate] = []
        self._vectors: dict[int, np.ndarray] = {}
        self.generation = 0

    def invalidate(self) -> None:
        self.generation += 1

    def _refresh(self, session: Session) -> None:
        if self._generation == self.generation:
            return
        documents = session.scalars(
            select(DocumentRow).options(
                selectinload(DocumentRow.versions).selectinload(VersionRow.passages)
            )
        ).all()
        candidates = []
        for doc in documents:
            spans = {i.key: i for i in intervals(revisions(doc))}
            for v in doc.versions:
                for p in v.passages:
                    candidates.append(
                        Candidate(
                            p.id,
                            p.text,
                            doc.id,
                            doc.title,
                            v.id,
                            v.number,
                            len(doc.versions),
                            spans[v.id],
                        )
                    )
        self._candidates = candidates
        self._generation = self.generation

    def search(
        self,
        session: Session,
        query: str,
        *,
        as_of: date,
        k: int = 10,
        include_unknown: bool = True,
    ) -> tuple[list[KbHit], str]:
        with self._lock:
            self._refresh(session)
            pool = []
            for c in self._candidates:
                status = status_at(c.interval, as_of)
                if status is Status.VALID or (include_unknown and status is Status.UNKNOWN):
                    pool.append((c, status))
            if not pool or not tokenize(query):
                return [], "lexical"
            documents = [Document(global_doc_id=c.passage_id, text=c.text) for c, _ in pool]
            has_tokens = any(tokenize(d.text) for d in documents)
            lexical_index = TokenizedBM25(documents, tokenize) if has_tokens else None
            depth = max(k * 5, 50)
            rankings: list[Sequence[Hit]] = []
            if lexical_index is not None:
                # Keep passages sharing a query term; BM25 can score them <= 0 in tiny corpora
                # where every passage contains the term, so the score sign is not a filter.
                terms = set(tokenize(query))
                matching = {c.passage_id for c, _ in pool if terms & set(tokenize(c.text))}
                scores = lexical_index.scores(query)
                order = np.lexsort((lexical_index.doc_ids, -scores))
                rankings.append(
                    [
                        Hit(int(lexical_index.doc_ids[i]), float(scores[i]))
                        for i in order
                        if int(lexical_index.doc_ids[i]) in matching
                    ][:depth]
                )
            mode = "lexical"
            encoder = self._encoder_provider()
            if encoder is not None and hasattr(encoder, "encode_passages"):
                missing = [c for c, _ in pool if c.passage_id not in self._vectors]
                if missing:
                    vectors = encoder.encode_passages([c.text for c in missing])
                    self._vectors |= {
                        c.passage_id: v for c, v in zip(missing, vectors, strict=True)
                    }
                ids = np.array([c.passage_id for c, _ in pool], dtype=np.int64)
                matrix = np.stack([self._vectors[c.passage_id] for c, _ in pool])
                dense = matrix @ encoder.encode_query(query)
                order = np.lexsort((ids, -dense))[:depth]
                rankings.append([Hit(int(ids[i]), float(dense[i])) for i in order])
                mode = "hybrid"
            rankings = [r for r in rankings if r]
            if not rankings:
                return [], mode
            fused = (
                reciprocal_rank_fusion(rankings, k) if len(rankings) > 1 else list(rankings[0][:k])
            )
            by_id = {c.passage_id: (c, s) for c, s in pool}
            return [KbHit(by_id[h.doc_id][0], by_id[h.doc_id][1], h.score) for h in fused], mode
