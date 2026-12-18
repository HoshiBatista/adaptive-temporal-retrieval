"""CPU replay of actual HTTP metrics, published gold and committed execution code."""

import json
import subprocess
from pathlib import Path

import finalize_nc9_after_runs as comparison
import run_nc12_api as analysis
import run_nc13_api as configured
from verify_cuda_followup import git_source_digest

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.baseline import source_snapshot


def main():
    bench = configured.configure()
    data = json.loads(bench.EXPORT.read_text())
    replay = bench.verify_saved(data)
    revision = data["source"]["git_commit"]
    if git_source_digest(revision) != data["source"]["source_snapshot_sha256"]:
        raise ValueError("committed core snapshot mismatch")
    if (
        source_snapshot(Path.cwd())["source_snapshot_sha256"]
        != data["source"]["source_snapshot_sha256"]
    ):
        raise ValueError("current core snapshot drift")
    for path in (
        "experiments/run_nc13_api.py",
        "experiments/run_nc12_api.py",
        "experiments/run_nc11_api.py",
        "experiments/nc9_analysis.py",
        "docs/nc13_protocol.md",
        "configs/experiments/nc12_service_pipeline.json",
    ):
        if (
            subprocess.check_output(["git", "show", f"{revision}:{path}"])
            != Path(path).read_bytes()
        ):
            raise ValueError("execution helper differs from recorded commit")
    if sha256_file(Path("experiments/run_nc13_api.py")) != data["runner_sha256"]:
        raise ValueError("runner hash mismatch")
    if sha256_file(Path("experiments/run_nc11_api.py")) != data["helper_sha256"]:
        raise ValueError("helper hash mismatch")
    for path, digest in data["input_sha256"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("benchmark input drift")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    ids = set(data["query_ids"])
    if not ids <= set(split.query_ids("validation")):
        raise ValueError("non-validation query in workload")
    gold = {
        r.index: sorted(r.gold_docs_final_global)
        for r in load_archive_records(DEFAULT_ARCHIVE)
        if r.index in ids
    }
    for path in bench.ROOT.glob("*_c*.json"):
        for row in json.loads(path.read_text()):
            if sorted(row["gold"]) != gold[row["query_id"]]:
                raise ValueError("HTTP gold differs from original published judgments")
    work = Path("artifacts/nc13_api_verification_v1")
    work.mkdir(exist_ok=False)
    (work / "replay.json").write_text(json.dumps(data))
    actual = bench.EXPORT
    bench.EXPORT = work / "replay.json"
    analysis.analyze()
    comparison.same(json.loads(bench.EXPORT.read_text()), data)
    result = {
        "result_sha256": sha256_file(actual),
        "replay": replay,
        "published_gold_verified": True,
        "validation_only_verified": True,
        "committed_core_and_execution_helpers_verified": True,
        "paired_analysis_replayed": True,
        "recorded_working_tree_dirty": data["source"]["git_dirty"],
        "dirty_note": "dirty flag retained; relevant code/input hashes match recorded commit",
    }
    Path("experiments/results/nc13_api_verification_v1.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
