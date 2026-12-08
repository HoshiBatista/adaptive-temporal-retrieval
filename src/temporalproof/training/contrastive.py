"""Contrastive bi-encoder fine-tuning with mined hard negatives (train split only).

Pure pieces (negative mining, batching, false-negative masks, InfoNCE) are separated from
the model so they can be tested on CPU without weights.
"""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FinetuneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1729
    device: str = "mps"
    max_epochs: int = Field(3, ge=1)
    batch_size: int = Field(32, ge=2)
    sibling_negatives: int = Field(2, ge=0)
    rank_negatives: int = Field(5, ge=0)
    negative_max_rank: int = Field(100, ge=1)
    learning_rate: float = Field(2e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    warmup_fraction: float = Field(0.1, ge=0, lt=1)
    temperature: float = Field(0.05, gt=0)
    query_max_length: int = Field(128, ge=8, le=512)
    passage_train_max_length: int = Field(256, ge=8, le=512)
    passage_inference_max_length: int = Field(512, ge=8, le=512)
    inference_batch_size: int = Field(64, ge=1)
    internal_dev_modulus: int = Field(10, ge=2)
    rrf_offset: int = Field(60, ge=1)
    candidate_depth: int = Field(300, ge=1)
    # Ablation controls; defaults reproduce R2b exactly.
    stop_after_epoch: int | None = Field(None, ge=1)
    alias_protection: bool = True
    exclude_record_siblings: bool = False

    @model_validator(mode="after")
    def stop_within_schedule(self) -> Self:
        if self.stop_after_epoch is not None and self.stop_after_epoch > self.max_epochs:
            raise ValueError("stop_after_epoch must not exceed the scheduled max_epochs")
        if self.exclude_record_siblings and (self.sibling_negatives or not self.alias_protection):
            raise ValueError("record exclusion requires zero sibling quota and alias protection")
        return self

    def training_key(self, text_key: Mapping[int, str]) -> dict[int, str]:
        """Alias key for mining/masking; without protection only identical IDs collide."""
        if self.alias_protection:
            return dict(text_key)
        return {doc_id: f"id:{doc_id}" for doc_id in text_key}


@dataclass(frozen=True)
class Example:
    query_id: int
    query: str
    positive: int
    negatives: tuple[int, ...]


def _hash_order(seed: int, tag: str, items: Sequence[int]) -> list[int]:
    return sorted(items, key=lambda i: (hashlib.sha256(f"{seed}:{tag}:{i}".encode()).digest(), i))


def internal_dev_groups(groups: Sequence[Sequence[int]], seed: int, modulus: int) -> set[int]:
    """Train groups held out for epoch selection; keyed by each group's minimum query ID."""
    selected = set()
    for group in groups:
        digest = hashlib.sha256(f"{seed}:r2b-internal-dev:{min(group)}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % modulus == 0:
            selected.update(group)
    return selected


def mine_negatives(
    query_id: int,
    ranking: Sequence[int],
    relevant: set[int],
    siblings: Sequence[int],
    text_key: Mapping[int, str],
    *,
    sibling_count: int,
    rank_count: int,
    max_rank: int,
    seed: int,
    exclude_siblings: bool = False,
) -> tuple[int, ...]:
    """Judged record siblings first, then lexical candidates; never a positive or its alias.

    An alias is any passage whose normalized text equals a positive's text. Missing
    siblings are filled from ranked candidates so every query gets the same count when
    the pool allows it.
    """
    forbidden = {text_key[d] for d in relevant}
    if exclude_siblings:
        if sibling_count:
            raise ValueError("sibling quota conflicts with complete record exclusion")
        forbidden.update(text_key[d] for d in siblings)

    def eligible(doc_id: int) -> bool:
        return doc_id not in relevant and text_key[doc_id] not in forbidden

    chosen: list[int] = []
    for doc_id in _hash_order(seed, f"sibling:{query_id}", [d for d in siblings if eligible(d)]):
        if len(chosen) == sibling_count:
            break
        chosen.append(doc_id)
    pool = [d for d in ranking[:max_rank] if eligible(d) and d not in chosen]
    for doc_id in _hash_order(seed, f"rank:{query_id}", pool):
        if len(chosen) == sibling_count + rank_count:
            break
        chosen.append(doc_id)
    return tuple(chosen)


def build_examples(
    queries: Mapping[int, str],
    relevant: Mapping[int, set[int]],
    siblings: Mapping[int, Sequence[int]],
    rankings: Mapping[int, Sequence[int]],
    text_key: Mapping[int, str],
    config: FinetuneConfig,
    epoch: int,
) -> list[Example]:
    """One example per (query, positive); negatives are re-drawn per epoch."""
    examples = []
    for query_id in sorted(queries):
        negatives = mine_negatives(
            query_id,
            rankings[query_id],
            relevant[query_id],
            siblings[query_id],
            text_key,
            sibling_count=config.sibling_negatives,
            rank_count=config.rank_negatives,
            max_rank=config.negative_max_rank,
            seed=config.seed + epoch,
            exclude_siblings=config.exclude_record_siblings,
        )
        for positive in sorted(relevant[query_id]):
            examples.append(Example(query_id, queries[query_id], positive, negatives))
    return examples


def make_batches(examples: Sequence[Example], batch_size: int, seed: int, epoch: int):
    order = _hash_order(seed, f"batch-epoch:{epoch}", list(range(len(examples))))
    return [
        [examples[i] for i in order[start : start + batch_size]]
        for start in range(0, len(order), batch_size)
    ]


def batch_layout(
    batch: Sequence[Example],
    relevant: Mapping[int, set[int]],
    text_key: Mapping[int, str],
    excluded_by_query: Mapping[int, Sequence[int]] | None = None,
) -> tuple[list[int], list[int], list[list[bool]]]:
    """Passage IDs (positives first), each example's positive column, exclusion mask.

    A column is excluded for an example when it is relevant to that query, or an alias
    of a relevant passage, unless it is the example's own positive column.
    Optional record exclusions also cover other examples' positives and negatives,
    including their exact-text aliases; the own-positive exception remains intact.
    """
    passages = [e.positive for e in batch] + [d for e in batch for d in e.negatives]
    positive_columns = list(range(len(batch)))
    mask = []
    for row, example in enumerate(batch):
        gold = relevant[example.query_id]
        forbidden = {text_key[d] for d in gold}
        if excluded_by_query is not None:
            forbidden.update(text_key[d] for d in excluded_by_query[example.query_id])
        mask.append(
            [
                column != row and (doc_id in gold or text_key[doc_id] in forbidden)
                for column, doc_id in enumerate(passages)
            ]
        )
    return passages, positive_columns, mask


def info_nce(queries, passages, positive_columns, mask, temperature: float):
    """Cross-entropy over in-batch + hard negatives with false negatives masked out."""
    import torch

    logits = queries @ passages.T / temperature
    logits = logits.masked_fill(torch.as_tensor(mask, device=logits.device), float("-inf"))
    target = torch.as_tensor(positive_columns, device=logits.device)
    return torch.nn.functional.cross_entropy(logits, target)


def train_epoch(
    batches: Sequence[Sequence[Example]],
    embed: Callable[[list[str], str], object],
    passage_text: Mapping[int, str],
    relevant: Mapping[int, set[int]],
    text_key: Mapping[int, str],
    step: Callable[[object], None],
    temperature: float,
    on_step: Callable[[int, float], None] | None = None,
    *,
    excluded_by_query: Mapping[int, Sequence[int]] | None = None,
) -> list[float]:
    """Run one pass; `embed(texts, kind)` returns normalized tensors, `step(loss)` updates."""
    losses = []
    for batch in batches:
        passages, positives, mask = batch_layout(batch, relevant, text_key, excluded_by_query)
        query_vectors = embed([e.query for e in batch], "query")
        passage_vectors = embed([passage_text[d] for d in passages], "passage")
        loss = info_nce(query_vectors, passage_vectors, positives, mask, temperature)
        step(loss)
        losses.append(float(loss.detach().cpu()))
        if on_step is not None:
            on_step(len(losses), losses[-1])
    return losses
