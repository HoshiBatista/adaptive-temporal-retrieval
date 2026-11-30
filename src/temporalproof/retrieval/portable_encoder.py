"""Device-explicit E5 bi-encoder for MPS/CPU inference and fine-tuning.

The CUDA-only `E5Encoder` stays untouched for historical manifests. The tokenizer always
comes from the checksum-pinned base directory; model weights come from the base or a
fine-tuned checkpoint written by `save`.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.data.timelyqa import DatasetError
from temporalproof.retrieval.encoder import DEFAULT_MODEL, verify_model

DEVICES = ("mps", "cpu")
DIMENSION = 384


class PortableE5:
    """Mean pooling + L2 normalization with E5 `query: `/`passage: ` prefixes."""

    def __init__(
        self,
        weights: Path = DEFAULT_MODEL,
        *,
        device: str,
        base: Path = DEFAULT_MODEL,
        seed: int = 1729,
    ) -> None:
        verify_model(base)
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}")
        if device == "mps" and not torch.backends.mps.is_available():
            raise DatasetError("MPS unavailable; refusing an unreported CPU fallback")
        torch.manual_seed(seed)
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(
            base, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.model = AutoModel.from_pretrained(
            weights,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).to(device)
        self.weights_sha256 = sha256_file(weights / "model.safetensors")
        self.truncated_inputs = 0

    def enable_gradient_checkpointing(self) -> None:
        """Recompute activations in backward; same math, much lower MPS memory."""
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def embed(
        self,
        texts: Sequence[str],
        *,
        kind: str,
        max_length: int,
        chunk_size: int = 0,
        pad_multiple: int | None = None,
    ):
        """Differentiable pooled embeddings; caller controls train/eval mode and grad.

        A positive `chunk_size` runs separate forward calls and concatenates them. With
        gradient checkpointing this bounds backward recomputation memory per chunk; the
        computed function is unchanged. `pad_multiple` buckets padded lengths so MPS sees
        fewer distinct shapes; masked mean pooling ignores the extra padding.
        """
        if kind not in {"query", "passage"}:
            raise ValueError("E5 input kind must be query or passage")
        if 0 < chunk_size < len(texts):
            parts = [
                self.embed(
                    texts[i : i + chunk_size],
                    kind=kind,
                    max_length=max_length,
                    pad_multiple=pad_multiple,
                )
                for i in range(0, len(texts), chunk_size)
            ]
            return self.torch.cat(parts)
        tokens = self.tokenizer(
            [f"{kind}: {text}" for text in texts],
            padding=True,
            truncation=True,
            max_length=max_length,
            pad_to_multiple_of=pad_multiple,
            return_tensors="pt",
        )
        lengths = tokens["attention_mask"].sum(1)
        self.truncated_inputs += int((lengths == max_length).sum())
        tokens = {key: value.to(self.device) for key, value in tokens.items()}
        states = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).bool()
        pooled = states.masked_fill(~mask, 0).sum(1) / mask.sum(1)
        return self.torch.nn.functional.normalize(pooled, p=2, dim=1)

    def encode(
        self, texts: Sequence[str], *, kind: str, max_length: int = 512, batch_size: int = 64
    ) -> np.ndarray:
        """Inference in length-sorted batches; output keeps the input order."""
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        output = np.empty((len(texts), DIMENSION), dtype=np.float32)
        self.model.eval()
        with self.torch.inference_mode():
            for start in range(0, len(order), batch_size):
                chunk = order[start : start + batch_size]
                vectors = self.embed([texts[i] for i in chunk], kind=kind, max_length=max_length)
                output[chunk] = vectors.float().cpu().numpy()
        self.release_cache()
        return output

    def release_cache(self) -> None:
        if self.device == "mps":
            self.torch.mps.empty_cache()

    def save(self, directory: Path) -> str:
        directory.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(directory, safe_serialization=True)
        return sha256_file(directory / "model.safetensors")
