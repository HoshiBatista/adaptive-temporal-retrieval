"""Extended matched-origin training, preserving the executed NC20/21 sources."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import run_nc20_encoder as original

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import normalize

ROOT = Path("artifacts/nc27_training_v1")
PLAN = Path("configs/experiments/nc27_training_v1.json")
PROTOCOL = Path("docs/nc27_training_protocol_ru.md")
OLD = Path("artifacts/nc21_controlled_v2")
OLDPLAN = Path("configs/experiments/nc21_controlled_v2.json")


def schedules(plan):
    previous = original.pilot.read(OLD / "base/schedules.json")
    records, docs, lexical = original.input_data(plan["fit_ids"])
    keys = {d: normalize(doc.text) for d, doc in docs.items()}
    ids = np.array(sorted(docs))
    base = Path("artifacts/nc20_encoder_v1/base")
    vectors = np.load(base / "corpus512.npy", mmap_mode="r")
    queries = np.load(base / "fit_queries.npy")
    qpos = {q: i for i, q in enumerate(plan["fit_ids"])}
    rng = np.random.default_rng(1729)
    derived = {name: [] for name in ("random", "bm25", "dense", "mixed")}
    for row in previous["matched_source"]:
        q = row["query_id"]
        forbidden = {keys[d] for d in records[q]["gold"]}
        count = len({keys[d] for d in row["negatives"]})
        sparse = lexical[q]
        # input_data lexical entries are document IDs in the pinned mining pool.
        hard = ids[np.lexsort((ids, -np.asarray(vectors @ queries[qpos[q]])))].tolist()
        random = rng.permutation(ids).tolist()
        mixed = [d for pair in zip(sparse, hard, strict=False) for d in pair]
        for name, pool in [
            ("random", random),
            ("bm25", sparse + random),
            ("dense", hard),
            ("mixed", mixed + random),
        ]:
            chosen = []
            seen = set(forbidden)
            for d in pool:
                d = int(d)
                if keys[d] not in seen:
                    chosen.append(d)
                    seen.add(keys[d])
                if len(chosen) == count:
                    break
            if len(chosen) != count:
                raise ValueError("insufficient negative pool")
            chosen += [chosen[0]] * (7 - len(chosen))
            derived[name].append(row | {"negatives": chosen})
    return previous | derived


def prepare():
    plan = original.pilot.read(OLDPLAN)
    original.pilot.check(plan)
    source = original.pilot.read(OLD / "base/schedules.json")["matched_source"]
    plan["steps"] = math.ceil(3 * len(source) / 32)
    plan["warmup_steps"] = 25
    plan["jobs"] = {
        f"{name}{seed}": {"optimizer_seed": seed, "mining_seed": 1729, "support": name, "anchor": 0}
        for name in ("matched_source", "matched_other")
        for seed in (1729, 1730, 1731)
    }
    plan["jobs"] |= {
        name: {"optimizer_seed": 1729, "mining_seed": 1729, "support": name, "anchor": 0}
        for name in ("random", "bm25", "dense", "mixed")
    }
    plan["hashes"] |= {
        str(p): sha256_file(p)
        for p in (Path(__file__), PROTOCOL, OLD / "base/terminal.json", OLD / "base/schedules.json")
    }
    plan["scope"] = "Three-pass common-support negative-origin development"
    original.pilot.write_new(PLAN, plan)
    print(json.dumps({"steps": plan["steps"], "jobs": list(plan["jobs"])}))


def stage():
    plan = original.pilot.read(PLAN)
    original.pilot.check(plan)
    if ROOT.exists():
        raise ValueError("new root required")
    terminal = original.pilot.read(OLD / "base/terminal.json")
    if terminal["plan_sha256"] != sha256_file(OLDPLAN):
        raise ValueError("parent teacher plan drift")
    for name, digest in terminal["hashes"].items():
        if sha256_file(OLD / "base" / name) != digest:
            raise ValueError("parent teacher array drift")
    values = schedules(plan)
    _, docs, _ = original.input_data(plan["fit_ids"])
    keys = {d: normalize(doc.text) for d, doc in docs.items()}
    support = [(r["query_id"], r["positive"]) for r in values["matched_source"]]
    counts = [len({keys[d] for d in r["negatives"]}) for r in values["matched_source"]]
    for rows in values.values():
        if [(r["query_id"], r["positive"]) for r in rows] != support:
            raise ValueError("support drift")
        if [len({keys[d] for d in r["negatives"]}) for r in rows] != counts:
            raise ValueError("unique-negative imbalance")
    base = ROOT / "base"
    base.mkdir(parents=True)
    for name in ("corpus256.npy", "corpus512.npy", "fit_queries.npy", "score_queries.npy"):
        os.link(OLD / "base" / name, base / name)
    original.pilot.write_new(base / "schedules.json", values)
    original.pilot.write_new(
        base / "terminal.json",
        {
            "state": "finished",
            "plan_sha256": sha256_file(PLAN),
            "matching_gate": True,
            "schedule_digests": {name: original.digest_rows(rows) for name, rows in values.items()},
            "hashes": {p.name: sha256_file(p) for p in base.iterdir() if p.is_file()},
        },
    )
    print("NC27 staged verified teacher lineage and ten fixed schedules")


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
