"""User-authorized one-shot verification/commit/push after both NC9 queues terminate."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import run_nc9_external as external
import run_nc9_matched_steps as nc9
from nc9_analysis import contrast, repeat_stability, router_decisions, score_router

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.selective_latency import selective_fusion

MONITOR = Path("artifacts/research_nc9_20261210/finalizer")
SCRIPT = Path("experiments/finalize_nc9_after_runs.py")
TEST = Path("tests/test_nc9_finalizer.py")
VERIFIED = Path("experiments/results/nc9_verification_v1.json")
TERMINAL = Path("experiments/results/nc9_external_terminal_v1.json")
REPORT = Path("docs/nc9_completed_results.md")
CURRENT = Path("docs/agent/CURRENT_STATUS.md")
QUEUE = Path("docs/nc_work_queue.md")
ALLOWED = {
    str(p)
    for p in (SCRIPT, TEST, VERIFIED, TERMINAL, REPORT, CURRENT, QUEUE, nc9.EXPORT, external.EXPORT)
}
TERMINAL_STATES = {"finished", "failed", "budget_exhausted", "stopped_by_user"}


def read(path):
    return json.loads(path.read_text())


def same(actual, expected):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError("replay dictionary mismatch")
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError("replay sequence mismatch")
        for a, b in zip(actual, expected, strict=True):
            same(a, b)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not math.isfinite(float(actual)) or not math.isclose(
            actual, expected, abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError("replay numeric mismatch")
    elif actual != expected:
        raise ValueError("replay value mismatch")


def frozen(root):
    data = read(root / "frozen_inputs.json")
    for path, digest in data["hashes"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("experiment frozen input drift")
    if (
        source_snapshot(Path.cwd())["source_snapshot_sha256"]
        != data["source"]["source_snapshot_sha256"]
    ):
        raise ValueError("core source drift")
    return data["source"]


def verify_nc9():
    source = frozen(nc9.ROOT)
    result, plan = read(nc9.EXPORT), read(nc9.PLAN)
    if read(nc9.ROOT / "status.json")["state"] != "finished":
        raise ValueError("NC9 is not complete")
    for p, key in ((nc9.PLAN, "plan_sha256"), (nc9.PROTOCOL, "protocol_sha256")):
        same(sha256_file(p), result[key])
    same(source["git_commit"], result["source_commit"])
    old = nc9.old
    old.reference()
    if sha256_file(old.nf.DEFAULT_ARCHIVE) != plan["archive_sha256"]:
        raise ValueError("archive drift")
    records = {r.index: r for r in old.nf.load_archive_records(old.nf.DEFAULT_ARCHIVE)}
    reference = {r["query_id"]: r for r in old.nf.read_rows(old.REFERENCE / "predictions.jsonl")}
    baseline = {r["query_id"]: r for r in old.nf.read_rows(old.REFERENCE / "outcomes.jsonl")}
    ids = plan["score_ids"]
    groups = [str(plan["group_of"][str(q)]) for q in ids]
    values = {}
    for name in plan["jobs"]:
        trace = old.nf.read_rows(nc9.ROOT / name / "training_trace.jsonl")
        same([r["step"] for r in trace], list(range(1, 389)))
        for step in (126, 388):
            path = nc9.ROOT / name / f"step{step}"
            rows, summary = nc9.verify_checkpoint(name, step, source)
            same(
                sha256_file(path / "summary.json"),
                result["checkpoints"][f"{name}_step{step}"]["summary_sha256"],
            )
            same(summary["spec"], plan["jobs"][name])
            same(summary["exposure"]["examples_consumed"], sum(r["examples"] for r in trace[:step]))
            hardware = summary["hardware"]
            if hardware["dtype"] != "float32" or hardware["tf32_matmul"] or hardware["tf32_cudnn"]:
                raise ValueError("unexpected GPU execution mode")
            predictions = old.nf.read_rows(path / "predictions.jsonl")
            same([r["query_id"] for r in predictions], ids)
            same([r["query_id"] for r in rows], ids)
            for pred, row in zip(predictions, rows, strict=True):
                q = row["query_id"]
                fast = reference[q]["rankings"]["fast"]
                same(
                    selective_fusion(fast, dict(zip(fast[:100], pred["logits"], strict=True)), 100),
                    pred["ranking"],
                )
                gold = set(records[q].gold_docs_final_global)
                same(
                    row,
                    {
                        "query_id": q,
                        "ndcg_at_10": ndcg_at_k(pred["ranking"], gold, 10),
                        "recall_at_10": recall_at_k(pred["ranking"], gold, 10),
                        "recall_at_100": recall_at_k(pred["ranking"], gold, 100),
                    },
                )
            values[name, step] = np.array([r["ndcg_at_10"] for r in rows])
            same(
                float(values[name, step].mean()),
                result["checkpoints"][f"{name}_step{step}"]["ndcg_at_10"],
            )
    contrasts = {}
    for seed in (1729, 1730, 1731):
        for step in (126, 388):
            contrasts[f"full_minus400_seed{seed}_step{step}"] = contrast(
                values[f"n1241_seed{seed}", step], values[f"n400_seed{seed}", step], groups, 12
            )
        for size in (400, 1241):
            name = f"n{size}_seed{seed}"
            contrasts[f"high_minus_low_{name}"] = contrast(
                values[name, 388], values[name, 126], groups, 12
            )
    same(contrasts, result["primary_size_step_contrasts"])
    gains = {
        q: [
            float(values[f"n1241_seed{s}", 388][i] - baseline[q]["quality"]["fast"]["ndcg_at_10"])
            for s in (1729, 1730, 1731)
        ]
        for i, q in enumerate(ids)
    }
    train, test = plan["router_train_ids"], plan["router_score_ids"]
    saved = read(nc9.ROOT / "router_decisions.json")
    same(saved["score_ids"], test)
    policies = router_decisions(
        {q: reference[q]["features"] for q in ids}, ids, train, test, [gains[q] for q in train]
    )
    same(policies, saved["policies"])
    routing = score_router(
        saved["policies"],
        [baseline[q]["quality"]["fast"]["ndcg_at_10"] for q in test],
        [gains[q] for q in test],
        [str(plan["group_of"][str(q)]) for q in test],
    )
    routing.update(
        train_queries=len(train),
        score_queries=len(test),
        decisions_sha256=sha256_file(nc9.ROOT / "router_decisions.json"),
    )
    routing["repeated_target_stability"] = repeat_stability([gains[q] for q in ids])
    same(routing, result["router_diagnostic"])
    return {
        "result_sha256": sha256_file(nc9.EXPORT),
        "checkpoints_verified": 12,
        "query_traces_verified": 12 * len(ids),
        "primary_contrasts_replayed": 12,
        "router_primary_contrasts_replayed": 7,
    }


def verify_external(terminal):
    source = frozen(external.ROOT)
    plan = read(external.PLAN)
    same(external.prepare(), plan)
    completed = [j["domain"] for j in terminal["jobs"] if j["state"] == "finished"]
    import pyarrow.parquet as pq

    from temporalproof.training.listwise import rerank

    manifest = read(external.MANIFEST)
    raw = Path("data/raw/tempo") / manifest["revision"]
    checks = {}
    for domain in completed:
        path = external.ROOT / domain
        summary = read(path / "summary.json")
        for file, digest in summary["hashes"].items():
            same(sha256_file(path / file), digest)
        for profile in summary["profiles"].values():
            if profile["device"] != "cuda" or profile["tf32_matmul"] or profile["tf32_cudnn"]:
                raise ValueError("external CUDA execution mismatch")
        ids = read(path / "document_ids.json")
        lookup = {d: i for i, d in enumerate(ids)}
        golds = {
            r["id"]: {lookup[d] for d in r["gold_ids"]}
            for r in pq.read_table(raw / f"examples/{domain}.parquet").to_pylist()
        }
        traces = {
            tag: {
                r["query_id"]: r for r in external.old.nf.read_rows(path / f"ce_{tag}_traces.jsonl")
            }
            for tag in ("zero", "tuned")
        }
        outcomes = external.old.nf.read_rows(path / "outcomes.jsonl")
        ranks = external.old.nf.read_rows(path / "rankings.jsonl")
        decisions = external.old.nf.read_rows(path / "predeep_decisions.jsonl")
        same([r["query_id"] for r in ranks], [r["query_id"] for r in outcomes])
        same([r["query_id"] for r in ranks], [r["query_id"] for r in decisions])
        for row, out, decision in zip(ranks, outcomes, decisions, strict=True):
            q = row["query_id"]
            rankings = row["rankings"]
            fast = rankings["tuned_hybrid"]
            for tag in ("zero", "tuned"):
                logits = traces[tag][q]["logits"]
                fused = selective_fusion(fast, dict(zip(fast[:100], logits, strict=True)), 100)
                same(fused, rankings[f"{tag}_fusion"])
                if tag == "tuned":
                    same(rerank(fast, logits, 100), rankings["ce_direct"])
                    for k in (25, 50):
                        same(
                            selective_fusion(fast, dict(zip(fast[:k], logits[:k], strict=True)), k),
                            rankings[f"fixed{k}"],
                        )
                    same(fused if decision["deep"] else fast, rankings["router"])
                    same(fused if decision["margin_deep"] else fast, rankings["margin_rule"])
            for name, ranking in rankings.items():
                same(
                    out["quality"][name],
                    {
                        "ndcg_at_10": ndcg_at_k(ranking, golds[q], 10),
                        "recall_at_10": recall_at_k(ranking, golds[q], 10),
                        "recall_at_100": recall_at_k(ranking, golds[q], 100),
                    },
                )
        checks[domain] = {
            "queries": len(ranks),
            "summary_sha256": sha256_file(path / "summary.json"),
        }
    if terminal["state"] == "finished":
        actual = read(external.EXPORT)
        original = external.EXPORT
        try:
            external.EXPORT = MONITOR / "external_replay.json"
            external.aggregate(plan, source)
            same(read(external.EXPORT), actual)
        finally:
            external.EXPORT = original
    return {
        "state": terminal["state"],
        "completed_domains_verified": checks,
        "result_sha256": sha256_file(external.EXPORT) if terminal["state"] == "finished" else None,
    }


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], text=True, cwd=cwd).strip()


def guard(head, allowed=ALLOWED, cwd=None):
    if (
        git("rev-parse", "HEAD", cwd=cwd) != head
        or git("branch", "--show-current", cwd=cwd) != "main"
    ):
        raise ValueError("HEAD/branch changed; preserve user work")
    if git("diff", "--cached", "--name-only", cwd=cwd):
        raise ValueError("index contains unrelated staged work")
    raw = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=cwd
    )
    for entry in raw.decode().split("\0"):
        if not entry:
            continue
        if "R" in entry[:2] or "C" in entry[:2] or entry[3:] not in allowed:
            raise ValueError("unexpected repository changes; preserve user work")


def report(terminal):
    result = read(nc9.EXPORT)
    lines = [
        "# NC9 completed results and external terminal status",
        "",
        "Generated after terminal queue states; CPU verification passed. No new neural inference.",
        "",
        "NC9:6/6trajectories,12checkpoints,409development queries/399groups.",
        "Matched-update comparisons are conditional on fixed E5/pools and three paired seeds.",
        "Corrected levels: size/steps99.5833%, router99.2857%, external98.3333%.",
        "",
        "| Contrast | Delta nDCG10 | Corrected group interval |",
        "|---|---:|---|",
    ]
    for name, c in result["primary_size_step_contrasts"].items():
        lines.append(
            f"|{name}|{c['delta']:+.6f}|[{c['interval'][0]:+.6f},{c['interval'][1]:+.6f}]|"
        )
    lines += ["", "Router primary contrasts (separate seven-comparison family):", ""]
    for name, c in result["router_diagnostic"]["primary_family"].items():
        lines.append(
            f"- {name}: {c['delta']:+.6f}, CI[{c['interval'][0]:+.6f},{c['interval'][1]:+.6f}]."
        )
    lines += ["", f"External terminal state: **{terminal['state']}**."]
    if terminal["state"] == "finished":
        final = read(external.EXPORT)
        lines += [f"All{final['queries']}queries/{final['groups']}groups evaluated.", ""]
        for name, c in final["primary_family"].items():
            lines.append(
                f"- {name}: {c['delta']:+.6f}, CI[{c['interval'][0]:+.6f},{c['interval'][1]:+.6f}]."
            )
        lines += ["", "All directions retained. No winner selection or new confirmatory families."]
    else:
        lines += [
            "External confirmation is INCOMPLETE. No complete external score is claimed.",
            "Raw partials and ignored logs are preserved; see terminal metadata export.",
        ]
    lines += [
        "",
        "Intervals crossing zero do not establish equivalence. Prior development exposure,",
        "query/group dependence and three-seed scope remain. No official full-protocol",
        "reproduction, native valid-time proof, novelty, p95 or live adaptive savings claim.",
        "Raw datasets, embeddings, checkpoints and logits remain outside Git.",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    entry = (
        "### NC9 terminal verification and authorized publication\n\n"
        f"- NC9 finished6/6, external state `{terminal['state']}`.\n"
        "  Both queues terminal; source freeze ended.\n"
        "- Frozen inputs/artifact hashes, per-query metrics and conditional aggregate contrasts\n"
        "  verified on CPU; see docs/nc9_completed_results.md and nc9_verification_v1.json.\n"
        "- Raw data/weights excluded; no new neural inference.\n"
        "  Native valid-time capability remains open.\n\n"
    )
    for path in (CURRENT, QUEUE):
        content = path.read_text()
        first, rest = content.split("\n", 1)
        path.write_text(first + "\n\n" + entry + rest.lstrip("\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--verify-nc9-only", action="store_true")
    args = parser.parse_args()
    if args.verify_nc9_only:
        print(json.dumps(verify_nc9()))
        return
    MONITOR.mkdir(exist_ok=False)
    if any(p.exists() for p in (VERIFIED, TERMINAL, REPORT)):
        raise ValueError("publication output already exists; preserve previous work")
    head = git("rev-parse", "HEAD")
    guard(head)
    remote = hashlib.sha256(git("remote", "get-url", "--push", "origin").encode()).hexdigest()
    baseline = {str(p): sha256_file(p) for p in (SCRIPT, TEST, CURRENT, QUEUE, nc9.EXPORT)}
    started = time.monotonic()
    state = {
        "state": "waiting",
        "expected_head": head,
        "started_utc": datetime.now(UTC).isoformat(),
    }

    def save():
        state.update(updated_utc=datetime.now(UTC).isoformat())
        temp = MONITOR / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(MONITOR / "status.json")

    save()
    try:
        while True:
            if (MONITOR / "cancel").exists():
                state["state"] = "cancelled"
                save()
                return
            terminal = read(external.ROOT / "status.json")
            training = read(nc9.ROOT / "status.json")
            if terminal["state"] in TERMINAL_STATES and training["state"] in TERMINAL_STATES:
                break
            if not args.watch:
                state["state"] = "not_finished"
                save()
                return
            if time.monotonic() - started > 14400:
                raise TimeoutError("finalizer wait cap exhausted")
            save()
            time.sleep(30)
        if "stopped_by_user" in (terminal["state"], training["state"]):
            state["state"] = "cancelled"
            save()
            return
        guard(head)
        for p, h in baseline.items():
            if sha256_file(Path(p)) != h:
                raise ValueError("publication files changed while waiting")
        state["state"] = "verifying"
        save()
        checks = {"nc9": verify_nc9(), "external": verify_external(terminal)}
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        with (MONITOR / "tests.log").open("x") as log:
            subprocess.run(
                [str(Path.cwd() / ".venv/bin/python"), "-m", "pytest", "-q"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=180,
                env=env,
            )
        checks.update(
            verification_utc=datetime.now(UTC).isoformat(),
            full_pytest_passed=True,
            source_snapshot_sha256=source_snapshot(Path.cwd())["source_snapshot_sha256"],
        )
        VERIFIED.write_text(json.dumps(checks, indent=2) + "\n")
        if terminal["state"] != "finished":
            TERMINAL.write_text(
                json.dumps(
                    {
                        "state": terminal["state"],
                        "jobs": terminal["jobs"],
                        "scope": "incomplete external attempt; no complete score",
                        "status_sha256": sha256_file(external.ROOT / "status.json"),
                    },
                    indent=2,
                )
                + "\n"
            )
        report(terminal)
        guard(head)
        if (MONITOR / "cancel").exists():
            state["state"] = "cancelled"
            save()
            return
        if not args.publish:
            state["state"] = "verified_not_published"
            save()
            return
        groups = [
            (
                [nc9.EXPORT, VERIFIED],
                "Record verified NC9 matched-step and router experiment results",
            ),
            (
                [external.EXPORT if terminal["state"] == "finished" else TERMINAL],
                "Record external confirmation results"
                if terminal["state"] == "finished"
                else "Record incomplete external experiment terminal status",
            ),
            (
                [SCRIPT, TEST, REPORT, CURRENT, QUEUE],
                "Document completed NC9 verification and publication handoff",
            ),
        ]
        for paths, title in groups:
            subprocess.run(["git", "add", "--", *[str(p) for p in paths]], check=True)
            subprocess.run(["git", "diff", "--cached", "--check"], check=True)
            subprocess.run(["git", "commit", "-m", title], check=True)
        state.update(state="committed", commit=git("rev-parse", "HEAD"))
        save()
        if (
            hashlib.sha256(git("remote", "get-url", "--push", "origin").encode()).hexdigest()
            != remote
        ):
            raise ValueError("remote push destination changed; do not publish")
        with (MONITOR / "push.log").open("x") as log:
            subprocess.run(
                ["git", "push", "origin", "HEAD:main"],
                check=True,
                timeout=120,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        state["state"] = "pushed"
        save()
    except BaseException as e:
        state.update(state="blocked", error_type=type(e).__name__, reason=str(e)[:300])
        save()
        raise


if __name__ == "__main__":
    main()
