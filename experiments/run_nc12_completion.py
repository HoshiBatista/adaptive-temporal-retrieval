"""Ordered NC12 verification, actual adaptive HTTP measurement and guarded publication."""

import json
from datetime import UTC, datetime
from pathlib import Path

import run_nc11_completion as controller
import run_nc12_api as api

from temporalproof.data.source import sha256_file


def verdict(result):
    lo, hi = result["interval"]
    return "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"


def report():
    external_path = Path("experiments/results/nc12_external_v1.json")
    external = json.loads(external_path.read_text())
    verified = json.loads(
        Path("experiments/results/nc12_external_verification_v1.json").read_text()
    )
    if verified["actual_result_sha256"] != sha256_file(external_path):
        raise ValueError("verified external export drift")
    api.configure()
    measured = json.loads(api.bench.EXPORT.read_text())
    replay = api.bench.verify_saved(measured)
    if not measured["learned_router_HTTP_measured"] or replay["requests_verified"] != 1200:
        raise ValueError("adaptive workload incomplete")
    target = Path("docs/nc12_completed_report.md")
    if target.exists():
        raise ValueError("report exists; preserve completed publication")
    lines = [
        "# NC12: external variant and live adaptive HTTP",
        "",
        f"Verified {datetime.now(UTC).isoformat()}.",
        f"External {external['queries']}queries / {external['groups']}groups, full corpora.",
        "Explicit longest_first384 CE variant; not original NC9/NC10 or official TEMPO.",
        "History E5 tensors/index reused with identity/hash checks; times include cache reuse.",
        "Truncation can remove parts of long questions, including temporal information.",
        "",
        "| External contrast | Delta nDCG10 | Bonferroni98.3333% interval | Verdict |",
        "|---|---:|---|---|",
    ]
    for name, result in external["primary_family"].items():
        lo, hi = result["interval"]
        lines.append(f"|{name}|{result['delta']:.6f}|[{lo:.6f}, {hi:.6f}]|{verdict(result)}|")
    lines.extend(
        [
            "",
            "HTTP uses frozen N1-inner0 models, not the historical full R2b/R3 deployment.",
            "100previously observed Company validation queries, one loopback CUDA server,",
            "six methods measured independently at concurrency1/2,1200requests.",
            "Query insertion time unknown; candidate insertion retained. No retraining.",
            "",
            "| Method/workload | p50 ms | p95 ms | Requests/s | Mean CE pairs |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, result in measured["methods"].items():
        lines.append(
            f"|{name}|{result['p50_ms']:.2f}|{result['p95_ms']:.2f}|"
            f"{result['requests_per_second']:.2f}|{result['mean_ce_pairs']:.2f}|"
        )
    analysis = measured["analysis"]
    primary = analysis["primary_adaptive_minus_same_fraction_random"]
    lines.extend(
        [
            "",
            "| Method | nDCG10 | Deep fraction | Losing >.05 vs fast |",
            "|---|---:|---|---:|",
        ]
    )
    for name, result in analysis["policies"].items():
        lines.append(
            f"|{name}|{result['ndcg_at_10']:.6f}|{result['deep_fraction']}|"
            f"{result['losing_more_than_005_vs_fast']}|"
        )
    lines.extend(
        [
            "",
            f"Live-policy quality contrast: {json.dumps(primary)}; verdict {verdict(primary)}.",
            "95%paired group interval,2000draws/seed1729, one predeclared contrast.",
            "Concurrency repetitions are not independent quality samples; analysis uses c1.",
            "Same-rate random expectation is offline. The live random control has fixedp=.25;",
            "its actual route fraction can differ. These do not prove matched milliseconds.",
            "Native valid-time capability remains open; no broad novelty/production claim.",
            "",
            "[Protocol](nc12_protocol.md),",
            "[external](../experiments/results/nc12_external_v1.json),",
            "[replay](../experiments/results/nc12_external_verification_v1.json),",
            "[HTTP](../experiments/results/nc12_api_v1.json).",
        ]
    )
    target.write_text("\n".join(lines) + "\n")
    controller.publish(target, "Consolidate verified NC12 external and adaptive HTTP evidence")
    matrix = Path("docs/thesis/evidence_matrix.md")
    text = matrix.read_text()
    updates = {
        "| Новый независимый перенос |": (
            "| Новый независимый перенос | NC12 external | Завершён и проверен; "
            "longest_first/BM25S вариант; см. ../nc12_completed_report.md |"
        ),
        "| Задержка HTTP-запроса |": (
            "| Задержка HTTP-запроса | NC12 API | Измерены static/adaptive/контроли; "
            "N1 profile, loopback concurrency1/2, см. ../nc12_completed_report.md |"
        ),
        "| Внешний роутер против random expectation той же доли CE |": (
            "| Внешний роутер против random expectation той же доли CE | NC12 P3 | "
            f"{verdict(external['primary_family']['P3_router'])}; см. ../nc12_completed_report.md |"
        ),
    }
    for prefix, replacement in updates.items():
        matching = [line for line in text.splitlines() if line.startswith(prefix)]
        if len(matching) != 1:
            raise ValueError("evidence matrix structure changed")
        text = text.replace(matching[0], replacement)
    matrix.write_text(text)
    controller.publish(matrix, "Update thesis evidence with verified NC12 measurement scope")
    current = Path("docs/agent/CURRENT_STATUS.md")
    heading, rest = current.read_text().split("\n", 1)
    current.write_text(
        heading + "\n\n### NC12 completed and verified\n\n"
        "- All three external domains and pooled metrics CPU-replayed successfully.\n"
        "- Live adaptive/static/control HTTP1200requests measured, real CE skipping tested.\n"
        "- docs/nc12_completed_report.md preserves conditional positive/negative verdicts.\n"
        "- Native valid-time empirical capability remains open. See controller status for push.\n"
        + rest
    )
    controller.publish(current, "Record verified external and live adaptive HTTP completion")


def configure():
    controller.ROOT = Path("artifacts/nc12_completion_v1")
    controller.EXTERNAL = Path("artifacts/nc12_external_v1/status.json")
    controller.PINNED = (
        "experiments/run_nc12_completion.py",
        "experiments/run_nc11_completion.py",
        "experiments/run_nc12_api.py",
        "experiments/run_nc11_api.py",
        "experiments/run_nc12_external.py",
        "experiments/run_nc10_external.py",
        "experiments/verify_nc12_external.py",
        "experiments/finalize_nc9_after_runs.py",
        "experiments/run_nc9_external.py",
        "experiments/nc9_external_support.py",
        "docs/nc12_protocol.md",
        "configs/experiments/nc12_service_pipeline.json",
        "docs/thesis/evidence_matrix.md",
    )
    controller.STAGES = (
        (
            "external_verification",
            "experiments/verify_nc12_external.py",
            600,
            "experiments/results/nc12_external_verification_v1.json",
            "Verify NC12 external ranks and contrasts",
        ),
        (
            "api_measurement",
            "experiments/run_nc12_api.py",
            1800,
            "experiments/results/nc12_api_v1.json",
            "Record actual CUDA adaptive HTTP quality and latency",
        ),
    )
    controller.PUBLICATIONS = {
        *(f"experiments/results/nc12_external_{d}_v1.json" for d in ("history", "hsm", "politics")),
        "experiments/results/nc12_external_v1.json",
        "experiments/results/nc12_external_verification_v1.json",
        "experiments/results/nc12_api_v1.json",
        "docs/nc12_completed_report.md",
        "docs/thesis/evidence_matrix.md",
        "docs/agent/CURRENT_STATUS.md",
        "docs/nc12_contribution_review_ru.md",
        "experiments/results/nc12_reproduction_v1.json",
    }
    controller.consolidate = report


if __name__ == "__main__":
    configure()
    controller.main()
