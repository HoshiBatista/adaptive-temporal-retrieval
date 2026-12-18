"""Sustained shape-varying inference with explicit resource-only cache release control."""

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

ROOT = Path("artifacts/nc13_allocator_profile_v1")
EXPORT = Path("experiments/results/nc13_allocator_profile_v1.json")


def prepare():
    import pyarrow.parquet as pq

    origin = Path("artifacts/nc12_external_v1")
    ids = json.loads((origin / "hsm/document_ids.json").read_text())[73728:77824]
    position = {d: i for i, d in enumerate(ids)}
    texts = {}
    raw = Path("data/raw/tempo/1dba7027d0afa628993c6dd794e9b68c657a6fac/documents/hsm.parquet")
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=2048, columns=["id", "content"]):
        for row in batch.to_pylist():
            if row["id"] in position:
                texts[position[row["id"]]] = row["content"]
    if len(texts) != 4096:
        raise ValueError("block coverage")
    order = sorted(texts, key=lambda i: (len(texts[i]), i))
    (ROOT / "input.json").write_text(json.dumps([texts[i] for i in order]))
    cache = origin / "embedding_chunks/hsm/passage_1a55775f5344_73728.npy"
    meta = json.loads(cache.with_suffix(".json").read_text())
    if sha256_file(cache) != meta["sha256"] or meta["identity"]["batch_size"] != 64:
        raise ValueError("original cache mismatch")
    np.save(ROOT / "reference.npy", np.load(cache, allow_pickle=False)[order])
    return {"cache_sha256": meta["sha256"], "input_sha256": sha256_file(ROOT / "input.json")}


def worker(mode):
    from temporalproof.retrieval.portable_device import device_profile
    from temporalproof.retrieval.portable_encoder import PortableE5

    model = PortableE5(device="cuda")
    model.model.eval()
    torch = model.torch
    texts = json.loads((ROOT / "input.json").read_text())
    reference = np.load(ROOT / "reference.npy", allow_pickle=False)
    output = np.empty_like(reference)
    started = time.monotonic()
    with torch.inference_mode(), (ROOT / f"{mode}_progress.jsonl").open("x") as log:
        for start in range(0, len(texts), 64):
            tick = time.monotonic()
            value = model.embed(texts[start : start + 64], kind="passage", max_length=512)
            output[start : start + 64] = value.float().cpu().numpy()
            if mode == "empty_cache":
                torch.cuda.empty_cache()
            row = {
                "start": start,
                "seconds": time.monotonic() - tick,
                "allocated": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "bitwise_equal": bool(
                    np.array_equal(output[start : start + 64], reference[start : start + 64])
                ),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
        flags = {"grad_enabled": torch.is_grad_enabled(), "model_training": model.model.training}
    out = {
        "mode": mode,
        "documents": len(texts),
        "seconds": time.monotonic() - started,
        "flags": flags,
        "profile": device_profile(torch, "cuda"),
        "bitwise_equal": bool(np.array_equal(output, reference)),
        "max_abs_error": float(np.max(np.abs(output - reference))),
    }
    (ROOT / f"{mode}.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit before pilot")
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
    results = {}
    for mode, limit in (("native", 90), ("empty_cache", 120)):
        with (ROOT / f"{mode}.log").open("x") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", __file__, "--mode", mode],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = child.wait(timeout=limit)
                results[mode] = {"returncode": code}
                if code == 0:
                    results[mode]["measurement"] = json.loads((ROOT / f"{mode}.json").read_text())
            except subprocess.TimeoutExpired:
                results[mode] = {"state": "timeout", "limit_seconds": limit}
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        progress = ROOT / f"{mode}_progress.jsonl"
        if progress.exists():
            rows = [json.loads(line) for line in progress.read_text().splitlines()]
            results[mode]["completed_batches"] = len(rows)
            results[mode]["max_reserved_bytes"] = max((r["reserved"] for r in rows), default=0)
    EXPORT.write_text(
        json.dumps(
            {
                "scope": "runtime/allocator pilot; no quality selection",
                "source": source,
                "identity": identity,
                "modes": results,
                "protocol_sha256": sha256_file(Path("docs/nc13_allocator_protocol.md")),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("native", "empty_cache"))
    args = parser.parse_args()
    worker(args.mode) if args.mode else main()
