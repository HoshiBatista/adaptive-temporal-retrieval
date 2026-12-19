"""Additional random-negative optimizer seeds for the H10 specialization control."""

import argparse
import os
from pathlib import Path

import run_nc20_encoder as original

from temporalproof.data.source import sha256_file

ROOT = Path("artifacts/h10_training_v1")
PLAN = Path("configs/experiments/h10_v1.json")
PROTOCOL = Path("docs/h10_protocol_ru.md")
PARENT = Path("artifacts/nc27_training_v1")
PARENT_PLAN = Path("configs/experiments/nc27_training_v1.json")


def prepare():
    plan = original.pilot.read(PARENT_PLAN)
    original.pilot.check(plan)
    plan["jobs"] = {
        f"random{s}": {"optimizer_seed": s, "mining_seed": 1729, "support": "random", "anchor": 0}
        for s in (1730, 1731)
    }
    plan["scope"] = "H10 additional optimizer seeds on fixed NC27 random negatives"
    for p in (
        Path("experiments/run_h10.py"),
        PROTOCOL,
        PARENT / "base/terminal.json",
        PARENT / "base/schedules.json",
    ):
        plan["hashes"][str(p)] = sha256_file(p)
    original.pilot.write_new(PLAN, plan)


def stage():
    plan = original.pilot.read(PLAN)
    original.pilot.check(plan)
    parent = original.pilot.read(PARENT / "base/terminal.json")
    if parent["plan_sha256"] != sha256_file(PARENT_PLAN):
        raise ValueError("parent plan drift")
    for name, digest in parent["hashes"].items():
        if sha256_file(PARENT / "base" / name) != digest:
            raise ValueError("parent cache drift")
    base = ROOT / "base"
    base.mkdir(parents=True, exist_ok=False)
    for name in (
        "corpus256.npy",
        "corpus512.npy",
        "fit_queries.npy",
        "score_queries.npy",
        "schedules.json",
    ):
        os.link(PARENT / "base" / name, base / name)
    original.pilot.write_new(
        base / "terminal.json",
        parent
        | {
            "plan_sha256": sha256_file(PLAN),
            "hashes": {p.name: sha256_file(p) for p in base.iterdir()},
        },
    )


def configure():
    original.ROOT, original.PLAN, original.PROTOCOL = ROOT, PLAN, PROTOCOL
    return original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "stage", "job"])
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "stage":
        stage()
    else:
        configure().job(args.name)
