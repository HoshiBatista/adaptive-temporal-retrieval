"""Explicit CUDA gradient/checkpoint smoke; synthetic text, no benchmark outcomes."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from temporalproof.retrieval.portable_device import device_profile
from temporalproof.retrieval.portable_encoder import PortableE5
from temporalproof.retrieval.portable_reranker import PortableCrossEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    for name in ("e5", "cross_encoder"):
        start = perf_counter()
        model = PortableE5(device="cuda") if name == "e5" else PortableCrossEncoder(device="cuda")
        torch.cuda.reset_peak_memory_stats()
        model.enable_gradient_checkpointing()
        model.model.train()
        optimizer = torch.optim.AdamW(model.model.parameters(), lr=2e-5)
        if name == "e5":
            queries = [f"synthetic query {i} " + "query token " * 100 for i in range(32)]
            passages = [f"synthetic passage {i} " + "passage token " * 160 for i in range(256)]
            q = model.embed(queries, kind="query", max_length=128, pad_multiple=32)
            p = model.embed(
                passages, kind="passage", max_length=256, chunk_size=64, pad_multiple=32
            )
            loss = torch.nn.functional.cross_entropy(
                q @ p.T / 0.05, torch.arange(32, device="cuda") * 8
            )
        else:
            queries = [f"synthetic query {i // 8}" for i in range(128)]
            passages = [f"synthetic passage {i} " + "passage token " * 240 for i in range(128)]
            scores = model.logits(queries, passages, max_length=384, chunk_size=64, pad_multiple=32)
            loss = torch.nn.functional.cross_entropy(
                scores.view(16, 8), torch.zeros(16, dtype=torch.long, device="cuda")
            )
        assert torch.isfinite(loss)
        loss.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() for p in model.model.parameters()
        )
        optimizer.step()
        checkpoint = args.output / name
        digest = model.save(checkpoint)
        result[name] = {
            "loss": float(loss.detach()),
            "checkpoint_sha256": digest,
            "profile": device_profile(torch, "cuda"),
            "seconds": perf_counter() - start,
        }
        del optimizer, loss
        if name == "e5":
            del q, p
        else:
            del scores
        del model
        gc.collect()
        torch.cuda.empty_cache()
        restored = (
            PortableE5(checkpoint, device="cuda")
            if name == "e5"
            else PortableCrossEncoder(checkpoint, device="cuda")
        )
        assert restored.weights_sha256 == digest
        values = (
            restored.encode(["synthetic query"], kind="query", max_length=32, batch_size=1)
            if name == "e5"
            else restored.score(
                "synthetic query", ["synthetic passage"], max_length=32, batch_size=1
            )[0]
        )
        assert np.isfinite(values).all()
        del restored
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps({name: result[name]}), flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
