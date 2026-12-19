"""Sequential H10 jobs with per-job evidence commits and terminal failure recording."""

import json
import os
import subprocess
import sys
from pathlib import Path

import run_h10 as study

CONTROL = Path("artifacts/h10_control_v1")


def run(command, log):
    with log.open("x") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    if CONTROL.exists():
        raise ValueError("new controller root required")
    CONTROL.mkdir()
    study.original.pilot.check(study.original.pilot.read(study.PLAN))
    order = ["random1730", "random1731"]
    status = {"state": "running", "pid": os.getpid(), "completed": [], "jobs": order}

    def save():
        (CONTROL / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    save()
    try:
        for name in order:
            status["active"] = name
            save()
            run(
                [sys.executable, "-u", "experiments/run_h10.py", "job", "--name", name],
                CONTROL / f"{name}.log",
            )
            terminal = study.original.pilot.read(study.ROOT / name / "terminal.json")
            if terminal["state"] != "finished":
                raise ValueError("job did not finish")
            export = Path(f"experiments/results/h10_{name}_terminal_v1.json")
            study.original.pilot.write_new(export, terminal)
            subprocess.run(["git", "add", "--", str(export)], check=True)
            subprocess.run(
                ["git", "commit", "-m", f"Record H10 completed fixed-budget encoder {name}"],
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
        run([sys.executable, "experiments/analyze_h10.py"], CONTROL / "analysis.log")
        run(
            [sys.executable, "experiments/analyze_h10.py", "--verify"],
            CONTROL / "verification.log",
        )
        subprocess.run(["git", "add", "--", "experiments/results/h10_v1.json"], check=True)
        subprocess.run(
            ["git", "commit", "-m", "Record source-replayed H10 seed-averaged origin contrasts"],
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
