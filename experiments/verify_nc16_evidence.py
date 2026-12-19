"""CPU source-tree and original-gold replay of the completed NC16 workload."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import run_nc16_candidates as runner

from temporalproof.data.source import sha256_file

EXPORT = Path("experiments/results/nc16_verification_v1.json")


def verify():
    recorded = runner.read(runner.EXPORT)
    commit = recorded["source_commit"]
    paths = [
        "src/temporalproof",
        "experiments/run_nc16_candidates.py",
        "experiments/nc16_candidates.py",
        "docs/nc16_candidate_protocol.md",
        str(runner.PLAN),
    ]
    archive = subprocess.check_output(["git", "archive", commit, *paths])
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if member.isfile():
                original = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                if sha256_file(Path(member.name)) != original:
                    raise ValueError(f"recorded source differs: {member.name}")
                hashes[member.name] = original
    if runner.evaluate() != recorded:
        raise ValueError("measured pool/CE/metrics replay mismatch")
    runtime = recorded["runtime"]
    for kind in ("hardware_encoder", "hardware_ce"):
        h = runtime[kind]
        if h["device"] != "cuda" or h["dtype"] != "float32" or h["tf32_matmul"] or h["tf32_cudnn"]:
            raise ValueError("unexpected hardware/numerical recipe")
    if recorded["actual_ce_pairs"] != recorded["queries"] * 200:
        raise ValueError("actual measured pair budget mismatch")
    return {
        "recorded_commit": commit,
        "recorded_source_files_checked": len(hashes),
        "recorded_source_sha256": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
        "result_sha256": sha256_file(runner.EXPORT),
        "queries": recorded["queries"],
        "actual_ce_pairs": recorded["actual_ce_pairs"],
        "verification": "passed",
        "new_gpu_inference": False,
        "verifier_sha256": sha256_file(Path(__file__)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("source/gold verification export mismatch")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
