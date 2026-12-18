"""Bounded real HSM inference runtime pilot; no relevance outcomes or training."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot

ROOT = Path("artifacts/nc13_gpu_profile_v1")
EXPORT = Path("experiments/results/nc13_gpu_profile_v1.json")


def prepare():
    import pyarrow.parquet as pq

    original = Path("artifacts/nc12_external_v1")
    ids = json.loads((original / "hsm/document_ids.json").read_text())[73728:77824]
    positions = {v: i for i, v in enumerate(ids)}
    rows = {}
    raw = Path("data/raw/tempo/1dba7027d0afa628993c6dd794e9b68c657a6fac/documents/hsm.parquet")
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=2048, columns=["id", "content"]):
        for row in batch.to_pylist():
            if row["id"] in positions:
                rows[positions[row["id"]]] = row["content"]
    if len(rows) != 4096:
        raise ValueError("original block coverage mismatch")
    chosen = sorted(rows, key=lambda i: (len(rows[i]), i))[-64:]
    (ROOT / "input.json").write_text(
        json.dumps({"texts": [rows[i] for i in chosen], "offsets": chosen})
    )
    cache = original / "embedding_chunks/hsm/passage_1a55775f5344_73728.npy"
    meta = json.loads(cache.with_suffix(".json").read_text())
    if sha256_file(cache) != meta["sha256"]:
        raise ValueError("reference embedding cache drift")
    vectors = np.load(cache, mmap_mode="r", allow_pickle=False)
    np.save(ROOT / "reference.npy", vectors[chosen])
    return {"input_sha256": sha256_file(ROOT / "input.json"), "cache_sha256": meta["sha256"]}


def worker(size):
    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.retrieval.portable_encoder import PortableE5

    texts = json.loads((ROOT / "input.json").read_text())["texts"]
    model = PortableE5(device="cuda")
    torch = model.torch
    model.model.eval()
    phases = []

    def batch(text):
        timings = {}
        tick = time.perf_counter()
        inputs = model.tokenizer(
            ["passage: " + t for t in text],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        timings["tokenization_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        torch.cuda.synchronize()
        timings["h2d_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        states = model.model(**inputs).last_hidden_state
        torch.cuda.synchronize()
        timings["forward_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        mask = inputs["attention_mask"].unsqueeze(-1).bool()
        pooled = states.masked_fill(~mask, 0).sum(1) / mask.sum(1)
        value = torch.nn.functional.normalize(pooled, p=2, dim=1).float().cpu().numpy()
        timings["pool_and_d2h_seconds"] = time.perf_counter() - tick
        timings["shape"] = list(inputs["input_ids"].shape)
        return value, timings

    with torch.inference_mode():
        batch(texts[:size])
        torch.cuda.reset_peak_memory_stats()
        for repeat in range(2):
            values = []
            for start in range(0, len(texts), size):
                with (ROOT / f"b{size}_progress.jsonl").open("a") as log:
                    log.write(
                        json.dumps({"repeat": repeat, "start": start, "phase": "starting"}) + "\n"
                    )
                value, timing = batch(texts[start : start + size])
                values.append(value)
                phases.append(timing)
            np.save(ROOT / f"b{size}_vectors.npy", np.concatenate(values))
        inference_flags = {
            "grad_enabled": torch.is_grad_enabled(),
            "model_training": model.model.training,
        }
    actual = np.load(ROOT / f"b{size}_vectors.npy", allow_pickle=False)
    reference = np.load(ROOT / "reference.npy", allow_pickle=False)
    out = {
        "batch_size": size,
        "documents_per_sweep": len(texts),
        "sweeps": 2,
        "phases": phases,
        "profile": device_profile(torch, "cuda"),
        "flags": inference_flags,
        "weights_sha256": model.weights_sha256,
        "reference_bitwise_equal": bool(np.array_equal(actual, reference)),
        "reference_max_abs_error": float(np.max(np.abs(actual - reference))),
        "reference_allclose_atol_1e_6": bool(np.allclose(actual, reference, rtol=0, atol=1e-6)),
    }
    (ROOT / f"b{size}.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit pilot before CUDA")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip():
        raise ValueError("GPU occupied")
    ROOT.mkdir(exist_ok=False)
    identity = prepare()
    env = os.environ | {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    outcomes = {}
    for size in (16, 32, 64):
        with (ROOT / f"b{size}.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--batch", str(size)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=60)
                outcomes[str(size)] = {"returncode": code}
                if code == 0:
                    outcomes[str(size)]["measurement"] = json.loads(
                        (ROOT / f"b{size}.json").read_text()
                    )
            except subprocess.TimeoutExpired:
                outcomes[str(size)] = {"state": "timeout60s"}
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    EXPORT.write_text(
        json.dumps(
            {
                "scope": "runtime-only pilot; no quality selection",
                "source": source,
                "identity": identity,
                "batches": outcomes,
                "protocol_sha256": sha256_file(Path("docs/nc13_protocol.md")),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(16, 32, 64))
    args = parser.parse_args()
    worker(args.batch) if args.batch else main()
