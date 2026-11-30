"""Listwise cross-encoder fine-tuning (train split only) and rerank helpers.

Each training group is one published positive followed by mined hard negatives; the loss
is softmax cross-entropy with the positive at column 0. Negative mining reuses the R2b
policy (`contrastive.mine_negatives`), so positives and their text aliases never appear
as negatives.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from temporalproof.training.contrastive import Example


class RerankConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1729
    device: str = "mps"
    max_epochs: int = Field(2, ge=1)
    batch_groups: int = Field(16, ge=1)
    sibling_negatives: int = Field(2, ge=0)
    rank_negatives: int = Field(5, ge=1)
    negative_max_rank: int = Field(100, ge=1)
    learning_rate: float = Field(2e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    warmup_fraction: float = Field(0.1, ge=0, lt=1)
    pair_max_length: int = Field(384, ge=16, le=512)
    rerank_depth: int = Field(100, ge=1)
    inference_batch_size: int = Field(64, ge=1)
    internal_dev_modulus: int = Field(10, ge=2)
    train_forward_chunk: int = Field(64, ge=0)
    train_pad_multiple: int = Field(32, ge=1)


def group_pairs(batch: Sequence[Example]) -> tuple[list[str], list[int], int]:
    """Flatten groups to (query, passage-id) pairs; every group must be equally wide."""
    widths = {1 + len(e.negatives) for e in batch}
    if len(widths) != 1:
        raise ValueError("listwise groups need equal negative counts")
    queries, passages = [], []
    for example in batch:
        for doc_id in (example.positive, *example.negatives):
            queries.append(example.query)
            passages.append(doc_id)
    return queries, passages, widths.pop()


def listwise_loss(logits, width: int):
    """Softmax cross-entropy per group, positive in column 0."""
    import torch

    grouped = logits.view(-1, width)
    target = torch.zeros(grouped.shape[0], dtype=torch.long, device=grouped.device)
    return torch.nn.functional.cross_entropy(grouped, target)


def full_width(examples: Sequence[Example]) -> list[Example]:
    """Drop groups whose pool could not supply the configured negative count."""
    width = max((len(e.negatives) for e in examples), default=0)
    return [e for e in examples if len(e.negatives) == width]


def rerank(candidates: Sequence[int], scores: Sequence[float], depth: int) -> list[int]:
    """Reorder the top `depth` by score (ties keep first-stage order); keep the tail."""
    head = list(candidates[:depth])
    if len(scores) != len(head):
        raise ValueError("one score per reranked candidate is required")
    values = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite reranker scores")
    order = sorted(range(len(head)), key=lambda i: (-values[i], i))
    return [head[i] for i in order] + list(candidates[depth:])


def train_epoch(
    batches: Sequence[Sequence[Example]],
    logits: Callable[[list[str], list[str]], object],
    passage_text: Mapping[int, str],
    step: Callable[[object], None],
    on_step: Callable[[int, float], None] | None = None,
) -> list[float]:
    losses = []
    for batch in batches:
        queries, passages, width = group_pairs(batch)
        loss = listwise_loss(logits(queries, [passage_text[d] for d in passages]), width)
        step(loss)
        losses.append(float(loss.detach().cpu()))
        if on_step is not None:
            on_step(len(losses), losses[-1])
    return losses
