"""Bounded source-availability/schema audit; no foreign code, SQL, LLM or API-key use."""

import argparse
import csv
import io
import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import sha256_file

RAW = Path("data/raw/nc23_source_audit_v1")
EXPORT = Path("experiments/results/nc23_methods_audit_v1.json")
TDBENCH = "099092f11ce7e587c5b819a23fc52f34cc81fc13"
URLS = {
    "qtie_repository": "https://api.github.com/repos/ssoy0701/Q-TIE",
    "tempretriever_repository": "https://api.github.com/repos/DataScienceUIBK/TempRetriever",
    "tempretriever_commit": "https://api.github.com/repos/DataScienceUIBK/TempRetriever/commits/main",
    "nobel_mirror": "https://huggingface.co/api/datasets/LouisDo2108/temporal-nobel-prize",
    "tdbench_repository": "https://api.github.com/repos/ssoy0701/tdbench",
    "tdbench_tree": f"https://api.github.com/repos/ssoy0701/tdbench/git/trees/{TDBENCH}?recursive=1",
    "tdbench_readme": f"https://raw.githubusercontent.com/ssoy0701/tdbench/{TDBENCH}/README.md",
    "tdbench_medical_csv": f"https://raw.githubusercontent.com/ssoy0701/tdbench/{TDBENCH}/dataset/crafted/medical/medical.csv",
    "tdbench_medical_qa": f"https://raw.githubusercontent.com/ssoy0701/tdbench/{TDBENCH}/qa_pairs/medical/basic_sql_gpt4o.jsonl",
    "tdbench_evaluator": f"https://raw.githubusercontent.com/ssoy0701/tdbench/{TDBENCH}/src/evaluation/analyze_result.py",
}


def acquire():
    RAW.mkdir(exist_ok=False)
    records = []
    for name, url in URLS.items():
        row = {"name": name, "url": url}
        request = urllib.request.Request(
            url, headers={"User-Agent": "TemporalProof-research-audit"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                row["status"] = response.status
                body = response.read(2_000_001)
                if len(body) > 2_000_000:
                    raise ValueError("per-file2MBcap")
            path = RAW / name
            path.write_bytes(body)
            row.update({"bytes": len(body), "sha256": sha256_file(path)})
        except urllib.error.HTTPError as error:
            row.update({"status": error.code, "error_type": type(error).__name__})
        except Exception as error:
            row.update({"status": None, "error_type": type(error).__name__})
        records.append(row)
    with (RAW / "access.json").open("x") as stream:
        stream.write(
            json.dumps(
                {"observed_utc": datetime.now(UTC).isoformat(), "requests": records}, indent=2
            )
            + "\n"
        )


def audit():
    access = json.loads((RAW / "access.json").read_text())
    records = {r["name"]: r for r in access["requests"]}
    for name, row in records.items():
        if "sha256" in row and sha256_file(RAW / name) != row["sha256"]:
            raise ValueError("audited source drift")
    repo = json.loads((RAW / "tdbench_repository").read_text())
    tree = json.loads((RAW / "tdbench_tree").read_text())
    paths = [r["path"] for r in tree["tree"] if r["type"] == "blob"]
    csv_rows = list(csv.DictReader(io.StringIO((RAW / "tdbench_medical_csv").read_text())))
    qa = []
    for line in (RAW / "tdbench_medical_qa").read_text().splitlines()[:50]:
        qa.append(json.loads(line))
    schema = sorted({key for row in qa for key in row})
    return {
        "scope": "Source access and first50medical QA schema audit, not a retrieval score",
        "observed_utc": access["observed_utc"],
        "access": access["requests"],
        "tdbench_commit": TDBENCH,
        "tdbench_license_metadata": repo.get("license"),
        "tdbench_license_file_present": any(
            Path(p).name.casefold().startswith(("license", "copying")) for p in paths
        ),
        "tdbench_medical_rows": len(csv_rows),
        "tdbench_medical_columns": list(csv_rows[0]) if csv_rows else [],
        "tdbench_qa_rows_inspected": len(qa),
        "tdbench_qa_schema": schema,
        "tdbench_official_ir_qrel_file_present": any("qrel" in p.casefold() for p in paths),
        "tdbench_explicit_split_filename_present": any(
            Path(p).stem.casefold() in ("train", "dev", "test", "validation") for p in paths
        ),
        "foreign_code_or_sql_executed": False,
        "paid_or_external_llm_calls": False,
        "raw_redistribution": False,
        "native_document_validity_gate_closed": False,
        "qtie_full_reproduction_possible_from_checked_url": records["qtie_repository"]["status"]
        == 200,
        "tempretriever_repo_size": json.loads((RAW / "tempretriever_repository").read_text()).get(
            "size"
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "warning": (
            "Access failures are observed blockers, not proof of global nonexistence. "
            "SQL QA gold is not automatically document relevance/version applicability; "
            "rights and evaluator compatibility need separate resolution."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.acquire:
        acquire()
    result = audit()
    if args.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("source audit replay differs")
        print("NC23 saved source/schema audit replay passed")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "tdbench_qa_rows_inspected",
                        "tdbench_medical_rows",
                        "tdbench_qa_schema",
                    )
                }
            )
        )
