"""Declared pair-truncation repair, validated reuse of the failed NC10 E5 caches."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import run_nc10_external as runner

from temporalproof.data.source import sha256_file
from temporalproof.retrieval.pair_tokenizer import LongestFirstPairTokenizer

ROOT = Path("artifacts/nc12_external_v1")
PREVIOUS = Path("artifacts/nc10_external_v1")


def seed_caches():
    if ROOT.exists():
        return
    previous = json.loads((PREVIOUS / "status.json").read_text())
    if previous["state"] != "failed":
        raise ValueError("previous attempt must be terminal failed")
    # Embedding arithmetic stays identical; input/weight/length/batch/output hashes
    # are checked again by CheckpointEncoder before every reused tensor block.
    for path in (
        "src/temporalproof/retrieval/portable_encoder.py",
        "src/temporalproof/retrieval/portable_device.py",
        "src/temporalproof/retrieval/encoder.py",
    ):
        if (
            subprocess.check_output(["git", "show", f"{previous['source_commit']}:{path}"])
            != Path(path).read_bytes()
        ):
            raise ValueError("cached embedding implementation changed")
    ROOT.mkdir()

    def copy(source, destination):
        if Path(source).suffix == ".npy":
            os.link(source, destination)
        else:
            shutil.copy2(source, destination)
        return destination

    for name in ("indexes", "embedding_chunks"):
        shutil.copytree(PREVIOUS / name, ROOT / name, copy_function=copy)
    (ROOT / "cache_origin.json").write_text(
        json.dumps(
            {
                "root": str(PREVIOUS),
                "terminal_sha256": sha256_file(PREVIOUS / "status.json"),
                "source_commit": previous["source_commit"],
                "scope": "input-identity-validated sparse/E5 caches; no CE logits reused",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    import temporalproof.retrieval.portable_reranker as pr

    class PairBoundedCE(pr.PortableCrossEncoder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tokenizer = LongestFirstPairTokenizer(self.tokenizer)

    pr.PortableCrossEncoder = PairBoundedCE
    runner.ROOT = ROOT
    runner.PROTOCOL = Path("docs/nc12_protocol.md")
    runner.ENTRYPOINT = Path(__file__)
    runner.NAME = "nc12"
    runner.VARIANT = {
        "pair_truncation": "longest_first",
        "pair_max_tokens": 384,
        "cache_origin": str(PREVIOUS),
        "scope": "execution repair variant, not unchanged NC9/NC10 reproduction",
    }
    if not any(flag in sys.argv for flag in ("--domain", "--build")):
        seed_caches()
    runner.main()


if __name__ == "__main__":
    main()
