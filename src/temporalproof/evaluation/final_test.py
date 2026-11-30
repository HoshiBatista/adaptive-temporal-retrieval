"""F: single frozen evaluation of the final pipeline on Company Policies test447.

Uses exactly the T1 evaluator and the checksum-verified R2b/R3/R4 artifacts over the full
30,000-passage corpus, restricted to the frozen test query IDs with split groups. All
rankings and routing decisions are built before qrels are read. `--smoke` never touches
the test partition: it runs on a small validation subset instead.
"""

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from temporalproof.data.source import (
    ARCHIVE_SHA256,
    DEFAULT_ARCHIVE,
    REVISION,
    load_archive_records,
    sha256_file,
)
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, verify_split
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.transfer_t1 import TransferConfig, evaluate_domain, frozen_inputs

STAGE = "F"
SPLIT_SHA256 = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
PROTOCOL = Path("docs/final_test_protocol.md")
FAMILY_NAMES = {
    "P1_dense_finetuning": "F1_fast_path_vs_zero_shot_hybrid",
    "P2_deep_rerank": "F2_deep_rerank_vs_fast",
    "P3_router": "F3_router_vs_random",
}
TEST_QUERIES, TEST_GROUPS = 447, 435


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--smoke", action="store_true", help="validation subset, no test use")
    parser.add_argument("--smoke-r2b", type=str)
    parser.add_argument("--smoke-r3", type=str)
    parser.add_argument("--smoke-r4", type=str)
    parser.add_argument("--device", choices=("mps", "cpu"), help="smoke-only device override")
    parser.add_argument("--smoke-records", type=int, default=60)
    args = parser.parse_args(argv)
    config = TransferConfig.model_validate_json(args.config.read_text())
    if config.domains != ("company_policies",):
        parser.error("the final test is defined on Company Policies only")
    if not args.smoke and (args.device or args.smoke_r2b or args.smoke_r3 or args.smoke_r4):
        parser.error("overrides are only allowed with --smoke")
    if args.smoke:
        update = {"ce_zero_shot_sample_per_domain": 10}
        update |= {
            key: value
            for key, value in (
                ("device", args.device),
                ("r2b_run", args.smoke_r2b),
                ("r3_run", args.smoke_r3),
                ("r4_run", args.smoke_r4),
            )
            if value
        }
        config = config.model_copy(update=update)
    split_hash = sha256_file(args.split)
    if split_hash != SPLIT_SHA256:
        parser.error("the final test requires the frozen Company Policies split")
    if not args.smoke and not PROTOCOL.is_file():
        parser.error("the frozen final-test protocol document is missing")
    inputs = frozen_inputs(config, allow_smoke=args.smoke)
    r4 = json.loads((Path(config.r4_run) / "summary.json").read_text())
    inputs["r4_feature_depth"] = r4["config"]["feature_depth"]

    split = SplitManifest.model_validate_json(args.split.read_text())
    records = load_archive_records(args.archive)
    verify_split(split, records, ARCHIVE_SHA256)
    partition = "validation" if args.smoke else "test"
    groups = {q: f"{partition}:{min(g)}" for g in split.groups[partition] for q in g}
    query_ids = split.query_ids(partition)
    if args.smoke:
        ordered = sorted(records, key=lambda r: r.index)
        keep = {r.index for r in ordered[: args.smoke_records]} | set(query_ids[:20])
        records = [r for r in ordered if r.index in keep]
        query_ids = query_ids[:20]
    elif (len(query_ids), len(set(groups.values()))) != (TEST_QUERIES, TEST_GROUPS):
        raise DatasetError("unexpected test partition size")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    log = (args.output_dir / "log.txt").open("x", encoding="utf-8")

    def note(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    note(
        f"{partition}: {len(query_ids)} queries over "
        f"{sum(len(r.docs_ko) for r in records)} passages"
    )
    result, per_query = evaluate_domain(
        f"company_policies_{partition}", records, inputs, config, note, query_ids, groups
    )
    result["families"] = {FAMILY_NAMES[k]: v for k, v in result["families"].items()}
    with (args.output_dir / f"{partition}_per_query.jsonl").open("x") as stream:
        for row in per_query:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "stage": STAGE,
        "smoke": args.smoke,
        "partition": partition,
        "test_partition_analyzed": not args.smoke,
        "revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": split_hash,
        "config": config.model_dump(),
        "config_file_sha256": sha256_file(args.config),
        "protocol_sha256": sha256_file(PROTOCOL) if PROTOCOL.is_file() else None,
        "inputs": {
            **inputs["hashes"],
            "r2b_checkpoint_sha256": inputs["r2b_checkpoint_sha256"],
            "r3_checkpoint_sha256": inputs["r3_checkpoint_sha256"],
            "router_threshold": inputs["router_threshold"],
        },
        "m4_26_reference_not_paired": {"hybrid": 0.1863, "gated_rule": 0.1882},
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "result": result,
    }
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    note(json.dumps({k: v["delta"] for k, v in result["families"].items()}))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
