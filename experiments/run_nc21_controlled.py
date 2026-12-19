"""Pre-fit correction: equal unique-negative counts on a common query support."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import analyze_nc20_encoder as analysis
import run_nc20_encoder as original
from nc20_training_data import digest_rows

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import normalize

ORIGINAL_ROOT = Path("artifacts/nc20_encoder_v1")
ORIGINAL_PLAN = Path("configs/experiments/nc20_encoder_v1.json")
ROOT = Path("artifacts/nc21_controlled_v2")
PLAN = Path("configs/experiments/nc21_controlled_v2.json")
PROTOCOL = Path("docs/nc21_controlled_protocol_v2.md")
EXPORT = Path("experiments/results/nc21_encoder_v2.json")


def eligible(old):
    schedules = original.pilot.read(ORIGINAL_ROOT / "base/schedules.json")
    records, docs, _ = original.input_data(old["fit_ids"])
    keys = {d: normalize(doc.text) for d, doc in docs.items()}
    source, other = schedules["matched_source"], schedules["matched_other"]
    if [(r["query_id"], r["positive"]) for r in source] != [
        (r["query_id"], r["positive"]) for r in other
    ]:
        raise ValueError("different paired support")
    rejected = set()
    unequal = 0
    for left, right in zip(source, other, strict=True):
        if left["negatives"][2:] != right["negatives"][2:]:
            raise ValueError("different shared five negatives")
        a = {keys[d] for d in left["negatives"]}
        b = {keys[d] for d in right["negatives"]}
        if len(a) != len(b):
            rejected.add(left["query_id"])
            unequal += 1
    result = {
        name: [r for r in schedules[name] if r["query_id"] not in rejected]
        for name in ("matched_source", "matched_other")
    }
    return result, sorted(rejected), unequal


def prepare():
    old = original.pilot.read(ORIGINAL_PLAN)
    original.check_base(old)
    schedules, rejected, unequal = eligible(old)
    ids = sorted({r["query_id"] for r in schedules["matched_source"]})
    groups = {old["group_of"][str(q)] for q in ids}
    if len(groups) < 200:
        raise ValueError("corrected support below predeclared minimum")
    result = dict(old)
    result["jobs"] = {n: old["jobs"][n] for n in ("matched_source", "matched_other")}
    files = [
        Path("experiments/run_nc21_controlled.py"),
        PROTOCOL,
        ORIGINAL_ROOT / "base/terminal.json",
        ORIGINAL_ROOT / "base/schedules.json",
        ORIGINAL_ROOT / "base/matching.json",
    ]
    result["hashes"] = old["hashes"] | {str(p): sha256_file(p) for p in files}
    result["scope"] = (
        "Short-budget matched-origin development; equal unique-negative counts per paired row"
    )
    result["common_ids"] = ids
    result["excluded_query_ids_for_alias_balance"] = rejected
    result["unequal_paired_rows_before_correction"] = unequal
    result["schedule_digests"] = {k: digest_rows(v) for k, v in schedules.items()}
    original.pilot.write_new(PLAN, result)
    print(
        json.dumps(
            {
                "excluded_queries": len(rejected),
                "remaining_queries": len(ids),
                "remaining_groups": len(groups),
            }
        )
    )


def stage():
    plan = original.pilot.read(PLAN)
    original.pilot.check(plan)
    if (
        ROOT.exists()
        or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    ):
        raise ValueError("new root and clean committed source required")
    old = original.pilot.read(ORIGINAL_PLAN)
    original.check_base(old)
    schedules, rejected, unequal = eligible(old)
    if {k: digest_rows(v) for k, v in schedules.items()} != plan["schedule_digests"]:
        raise ValueError("frozen corrected schedule differs")
    base = ROOT / "base"
    base.mkdir(parents=True)
    for name in ("corpus256.npy", "corpus512.npy", "fit_queries.npy", "score_queries.npy"):
        os.link(ORIGINAL_ROOT / "base" / name, base / name)
    original.pilot.write_new(base / "schedules.json", schedules)
    matching = original.pilot.read(ORIGINAL_ROOT / "base/matching.json")
    pairs = [p for p in matching["pairs"] if p["query_id"] in set(plan["common_ids"])]
    original.pilot.write_new(
        base / "matching.json", {"queries": plan["common_ids"], "pairs": pairs}
    )
    original.pilot.write_new(
        base / "terminal.json",
        {
            "state": "finished",
            "plan_sha256": sha256_file(PLAN),
            "derived_from_terminal_sha256": sha256_file(ORIGINAL_ROOT / "base/terminal.json"),
            "schedule_digests": plan["schedule_digests"],
            "common_queries": len(plan["common_ids"]),
            "common_groups": len({plan["group_of"][str(q)] for q in plan["common_ids"]}),
            "matching_gate": True,
            "max_abs_cosine_difference": max(abs(p["cosine_difference"]) for p in pairs),
            "hashes": {p.name: sha256_file(p) for p in base.iterdir() if p.is_file()},
        },
    )


def configure():
    original.ROOT, original.PLAN, original.PROTOCOL = ROOT, PLAN, PROTOCOL
    return original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "stage", "job", "evaluate", "verify"))
    parser.add_argument("--name", choices=("matched_source", "matched_other"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "stage":
        stage()
    elif args.action == "job":
        configure().job(args.name)
    else:
        configure()
        result = analysis.evaluate(21)
        if args.action == "verify":
            if result != original.pilot.read(EXPORT):
                raise ValueError("controlled origin replay differs")
            print("NC21 corrected-support/source/embedding/gold/paired-interval replay passed")
        else:
            original.pilot.write_new(EXPORT, result)
            print(json.dumps(result["primary_family"]))
