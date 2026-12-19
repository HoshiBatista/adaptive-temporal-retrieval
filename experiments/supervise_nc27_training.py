"""Sequential NC27 jobs with per-job evidence commits and terminal failure recording."""

import json
import os
import subprocess
import sys
from pathlib import Path

import run_nc27_training as study

CONTROL = Path("artifacts/nc27_control_v1")


def run(command, log):
    with log.open("x") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    if CONTROL.exists():
        raise ValueError("new controller root required")
    CONTROL.mkdir()
    study.original.pilot.check(study.original.pilot.read(study.PLAN))
    order = [
        f"{name}{seed}"
        for seed in (1729, 1730, 1731)
        for name in ("matched_source", "matched_other")
    ] + ["random", "bm25", "dense", "mixed"]
    status = {"state": "running", "pid": os.getpid(), "completed": [], "jobs": order}

    def save():
        (CONTROL / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    save()
    try:
        for name in order:
            status["active"] = name
            save()
            run(
                [sys.executable, "-u", "experiments/run_nc27_training.py", "job", "--name", name],
                CONTROL / f"{name}.log",
            )
            terminal = study.original.pilot.read(study.ROOT / name / "terminal.json")
            if terminal["state"] != "finished":
                raise ValueError("job did not finish")
            export = Path(f"experiments/results/nc27_{name}_terminal_v1.json")
            study.original.pilot.write_new(export, terminal)
            subprocess.run(["git", "add", "--", str(export)], check=True)
            subprocess.run(
                ["git", "commit", "-m", f"Record NC27 completed fixed-budget encoder {name}"],
                check=True,
            )
            status["completed"].append(name)
            save()
            print(
                json.dumps({"job_finished": name, "completed": len(status["completed"])}),
                flush=True,
            )
        status["active"] = "analysis"
        save()
        run([sys.executable, "experiments/analyze_nc27_training.py"], CONTROL / "analysis.log")
        run(
            [sys.executable, "experiments/analyze_nc27_training.py", "--verify"],
            CONTROL / "verification.log",
        )
        subprocess.run(
            ["git", "add", "--", "experiments/results/nc27_training_v1.json"], check=True
        )
        subprocess.run(
            ["git", "commit", "-m", "Record source-replayed NC27 seed-averaged origin contrasts"],
            check=True,
        )
        status["state"] = "finished"
        status["active"] = None
        save()
        print(json.dumps(status), flush=True)
    except BaseException as exc:
        status["state"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


if __name__ == "__main__":
    main()
