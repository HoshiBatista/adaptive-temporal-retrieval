"""Research-result replay in an isolated CPU environment; no neural inference."""

import argparse
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import run_nc17_precision_http
import run_nc17_transfer
import verify_nc16_evidence
from check_nc17_confirmation import inspect as readiness

import temporalproof
from temporalproof.data.source import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise ValueError("isolated environment required")
    if not Path(temporalproof.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("package imported from outside the clean checkout")
    for package in ("numpy", "pydantic"):
        if not Path(importlib.util.find_spec(package).origin).is_relative_to(Path(sys.prefix)):
            raise ValueError("dependency imported from outside isolated environment")
    absent = {
        p: importlib.util.find_spec(p) is None
        for p in ("torch", "transformers", "sklearn", "mlflow")
    }
    if not all(absent.values()):
        raise ValueError("requires lightweight CPU replay profile")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("clean clone required")
    started = time.perf_counter()
    if run_nc17_transfer.evaluate() != run_nc17_transfer.read(run_nc17_transfer.EXPORT):
        raise ValueError("transfer replay failed")
    pilot = run_nc17_precision_http.configure()
    if pilot.evaluate() != pilot.read(pilot.EXPORT):
        raise ValueError("HTTP precision replay failed")
    old = verify_nc16_evidence.verify()
    if old != json.loads(verify_nc16_evidence.EXPORT.read_text()):
        raise ValueError("NC16 source/gold replay failed")
    ready = readiness()
    if ready["readiness"]["ready_for_confirmatory_inference"]:
        raise ValueError("unexpected NI readiness")
    versions = {
        p: importlib.metadata.version(p)
        for p in ("numpy", "pydantic", "rank-bm25", "temporalproof")
    }
    result = {
        "state": "passed",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.version.split()[0],
        "package_versions": versions,
        "large_packages_absent": absent,
        "replayed_queries": {
            "nc17_paired_dev": 592,
            "nc17_precision_http": 408,
            "nc16_candidates": 409,
        },
        "input_artifacts_supplied_from_original_host": True,
        "new_physical_machine": False,
        "new_neural_inference": False,
        "elapsed_seconds": time.perf_counter() - started,
        "script_sha256": sha256_file(Path(__file__)),
        "warning": "CPU replay with supplied inputs; no independent GPU run.",
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
