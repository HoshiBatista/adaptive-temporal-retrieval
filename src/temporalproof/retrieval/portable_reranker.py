"""Device-explicit cross-encoder for MPS/CPU inference and fine-tuning.

The CUDA-only `CrossEncoder` stays untouched for historical manifests. The tokenizer comes
from the checksum-pinned base directory; weights come from the base or a checkpoint.
"""

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.data.timelyqa import DatasetError
from temporalproof.retrieval.reranker import MINILM, ModelSpec, verify_model

DEVICES = ("mps", "cpu")


class PortableCrossEncoder:
    """Single relevance logit per (query, passage); higher is better."""

    def __init__(
        self,
        weights: Path | None = None,
        *,
        device: str,
        spec: ModelSpec = MINILM,
        seed: int = 1729,
    ) -> None:
        verify_model(spec.directory, spec)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}")
        if device == "mps" and not torch.backends.mps.is_available():
            raise DatasetError("MPS unavailable; refusing an unreported CPU fallback")
        torch.manual_seed(seed)
        weights = weights or spec.directory
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.directory, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            weights,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).to(device)
        if self.model.config.num_labels != 1:
            raise DatasetError("cross-encoder must expose one relevance logit")
        self.weights_sha256 = sha256_file(weights / "model.safetensors")
        self.truncated_pairs = 0

    def enable_gradient_checkpointing(self) -> None:
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def logits(
        self,
        queries: Sequence[str],
        passages: Sequence[str],
        *,
        max_length: int,
        chunk_size: int = 0,
        pad_multiple: int | None = None,
    ):
        """Differentiable logits; passages are truncated, queries are kept whole."""
        if len(queries) != len(passages):
            raise ValueError("queries and passages must align")
        if 0 < chunk_size < len(queries):
            return self.torch.cat(
                [
                    self.logits(
                        queries[i : i + chunk_size],
                        passages[i : i + chunk_size],
                        max_length=max_length,
                        pad_multiple=pad_multiple,
                    )
                    for i in range(0, len(queries), chunk_size)
                ]
            )
        tokens = self.tokenizer(
            list(queries),
            list(passages),
            padding=True,
            truncation="only_second",
            max_length=max_length,
            pad_to_multiple_of=pad_multiple,
            return_tensors="pt",
        )
        self.truncated_pairs += int((tokens["attention_mask"].sum(1) == max_length).sum())
        tokens = {key: value.to(self.device) for key, value in tokens.items()}
        output = self.model(**tokens).logits
        if output.shape != (len(queries), 1):
            raise DatasetError("unexpected cross-encoder logit shape")
        return output[:, 0]

    def score(
        self, query: str, passages: Sequence[str], *, max_length: int, batch_size: int
    ) -> tuple[np.ndarray, float]:
        """Inference scores in input order and wall seconds including device sync."""
        self.model.eval()
        started = time.perf_counter()
        parts = []
        with self.torch.inference_mode():
            for start in range(0, len(passages), batch_size):
                chunk = passages[start : start + batch_size]
                values = self.logits([query] * len(chunk), chunk, max_length=max_length)
                parts.append(values.float().cpu().numpy())
        seconds = time.perf_counter() - started
        return (np.concatenate(parts) if parts else np.empty(0, np.float32)), seconds

    def release_cache(self) -> None:
        if self.device == "mps":
            self.torch.mps.empty_cache()

    def save(self, directory: Path) -> str:
        directory.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(directory, safe_serialization=True)
        return sha256_file(directory / "model.safetensors")
