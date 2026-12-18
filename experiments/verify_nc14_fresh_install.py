"""Record isolated minimal-service environment, CPU contracts and standalone wheel smoke."""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot

ROOT = Path("artifacts/nc14_fresh_verification_v1")
EXPORT = Path("experiments/results/nc14_fresh_install_v1.json")
TESTS = (
    "tests/test_service_api.py",
    "tests/test_service_engine.py",
    "tests/test_service_routing.py",
    "tests/test_kb.py",
    "tests/test_temporal_validity.py",
    "tests/test_metrics.py",
    "tests/test_baseline.py",
    "tests/test_thesis_numbers.py",
    "tests/test_thesis_refs.py",
    "tests/test_thesis_xrefs.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=EXPORT)
    args = parser.parse_args()
    root, export = args.root, args.output
    input_presence = {name: Path(name).exists() for name in ("data/raw", "models")}
    prefix = Path(sys.prefix)
    if (
        sys.prefix == sys.base_prefix
        or "include-system-site-packages = false" not in (prefix / "pyvenv.cfg").read_text()
    ):
        raise ValueError("requires an isolated virtual environment")
    origins = {}
    for package in ("httpx2", "fastapi", "pydantic", "numpy"):
        path = Path(importlib.util.find_spec(package).origin)
        if not path.is_relative_to(prefix):
            raise ValueError("dependency imported from outside new venv")
        origins[package] = str(path.relative_to(prefix))
    absent = {
        p: importlib.util.find_spec(p) is None
        for p in ("torch", "transformers", "mlflow", "sklearn")
    }
    if not all(absent.values()):
        raise ValueError("minimal profile must not rely on ML/tracking transitive dependencies")
    root.mkdir(exist_ok=False)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
    commands = (
        [sys.executable, "-m", "pytest", "-q", "--junitxml=" + str(root / "tests.xml"), *TESTS],
        [sys.executable, "-I", "experiments/smoke_service_wheel.py", "--wheel", str(args.wheel)],
    )
    logs = []
    for i, command in enumerate(commands):
        log_path = root / f"check{i}.log"
        with log_path.open("x") as log:
            subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120
            )
        logs.append({"command": command, "log_sha256": sha256_file(log_path)})
    from xml.etree import ElementTree

    suites = ElementTree.parse(root / "tests.xml").getroot()
    counts = {
        k: sum(int(s.get(k, 0)) for s in suites.iter("testsuite"))
        for k in ("tests", "failures", "errors", "skipped")
    }
    source = source_snapshot(Path.cwd())
    result = {
        "scope": "new minimal-service venv from frozen lock; same host, cached dependency wheels",
        "checked_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "venv_isolated": True,
        "dependency_origins_relative_to_venv": origins,
        "absent_optional_modules": absent,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "tests": counts,
        "standalone_wheel_smoke_passed": True,
        "wheel_sha256": sha256_file(args.wheel),
        "pyproject_sha256": sha256_file(Path("pyproject.toml")),
        "lock_sha256": sha256_file(Path("uv.lock")),
        "source_commit": source["git_commit"],
        "source_snapshot_sha256": source["source_snapshot_sha256"],
        "git_dirty": source["git_dirty"],
        "raw_or_model_directories_present": input_presence,
        "checks": logs,
        "fresh_machine_or_gpu_environment_validated": False,
        "note": "Cached wheels; no model/data downloads or GPU tests.",
    }
    with export.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"tests": counts, "wheel_smoke": True}))


if __name__ == "__main__":
    main()
