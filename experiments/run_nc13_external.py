"""Identical-recipe continuation in a fresh root; preserve failed NC12 evidence."""

import json
import os
import shutil
import sys
from pathlib import Path

import run_nc10_external as runner
import run_nc12_external as previous

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.retrieval.pair_tokenizer import LongestFirstPairTokenizer

ROOT = Path("artifacts/nc13_external_resume_v1")
ORIGIN = Path("artifacts/nc12_external_v1")


def seed():
    original = json.loads((ORIGIN / "frozen_inputs.json").read_text())
    if (
        source_snapshot(Path.cwd())["source_snapshot_sha256"]
        != original["source"]["source_snapshot_sha256"]
    ):
        raise ValueError("original core source changed; no unchanged-recipe continuation")
    for path, digest in original["hashes"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("original execution input drift")
    previous.ROOT, previous.PREVIOUS = ROOT, ORIGIN
    previous.seed_caches()
    destination = ROOT / "history"
    if not destination.exists():
        summary = json.loads((ORIGIN / "history/summary.json").read_text())
        if summary["variant"]["pair_truncation"] != "longest_first":
            raise ValueError("completed domain recipe mismatch")
        for name, digest in summary["hashes"].items():
            if sha256_file(ORIGIN / "history" / name) != digest:
                raise ValueError("completed history artifact drift")

        def copy(source, target):
            if Path(source).suffix == ".npy":
                os.link(source, target)
            else:
                shutil.copy2(source, target)
            return target

        shutil.copytree(ORIGIN / "history", destination, copy_function=copy)


def main():
    import temporalproof.retrieval.portable_reranker as pr

    class PairBoundedCE(pr.PortableCrossEncoder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tokenizer = LongestFirstPairTokenizer(self.tokenizer)

    pr.PortableCrossEncoder = PairBoundedCE
    runner.ROOT = ROOT
    runner.PROTOCOL = Path("docs/nc13_protocol.md")
    runner.ENTRYPOINT = Path(__file__)
    runner.NAME = "nc13"
    runner.VARIANT = {
        "pair_truncation": "longest_first",
        "pair_max_tokens": 384,
        "continuation_of": str(ORIGIN),
        "recipe_changed": False,
        "encoder_batch_size": 64,
        "ce_batch_size": 64,
        "history_reused_after_hash_validation": True,
    }
    if not any(flag in sys.argv for flag in ("--domain", "--build")):
        seed()
    runner.main()


if __name__ == "__main__":
    main()
