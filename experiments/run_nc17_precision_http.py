"""Corrected precision collection with the HTTP request's query.strip normalization."""

import sys
from pathlib import Path

import run_nc17_precision as pilot

from temporalproof.data.source import sha256_file


def configure():
    original = pilot.projected_inputs

    def normalized(ids, *, labels=False):
        value = original(ids, labels=labels)
        if labels:
            return value
        documents, queries = value
        return documents, {q: text.strip() for q, text in queries.items()}

    pilot.projected_inputs = normalized
    pilot.ROOT = Path("artifacts/nc17_precision_http_v2")
    pilot.PLAN = Path("configs/experiments/nc17_precision_http_v2.json")
    pilot.PROTOCOL = Path("docs/nc17_precision_http_protocol_v2.md")
    pilot.EXPORT = Path("experiments/results/nc17_precision_http_v2.json")
    return pilot


if __name__ == "__main__":
    configured = configure()
    configured.main()
    if sys.argv[1:] == ["--prepare"]:
        plan = configured.read(configured.PLAN)
        plan["hashes"].update(
            {
                str(p): sha256_file(p)
                for p in (
                    Path("experiments/run_nc17_precision_http.py"),
                    Path("experiments/results/nc17_input_canonicalization_v1.json"),
                )
            }
        )
        plan["input_normalization"] = "HTTP SearchRequest query.strip; all408recollected"
        plan["supersedes_for_planning"] = "nc17_precision_v1 preserved as raw-input pilot"
        configured.PLAN.write_text(__import__("json").dumps(plan, indent=2, sort_keys=True) + "\n")
