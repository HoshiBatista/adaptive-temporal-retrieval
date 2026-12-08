"""Summarize bounded public metadata snapshots without opening new TEMPO query/label rows."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.data.tempo import CODE_REVISION, DATA_REVISION


def summarize(metadata, infos):
    if metadata["sha"] != DATA_REVISION:
        raise ValueError("dataset head changed; review revision before relying on counts")
    if any(info.get("partial") for info in infos.values()):
        raise ValueError("partial metadata cannot support domain counts")
    domains = set(infos["examples"]["dataset_info"]["splits"])
    if any(set(info["dataset_info"]["splits"]) != domains for info in infos.values()):
        raise ValueError("configuration domain mismatch")
    sizes = {p["rfilename"]: p["size"] for p in metadata["siblings"]}
    return {
        "dataset_revision": DATA_REVISION,
        "dataset_card_license": metadata["cardData"]["license"],
        "domains": {
            name: {
                "documents": infos["documents"]["dataset_info"]["splits"][name]["num_examples"],
                "queries": infos["examples"]["dataset_info"]["splits"][name]["num_examples"],
                "step_parent_rows": infos["steps"]["dataset_info"]["splits"][name]["num_examples"],
                "compressed_document_bytes": sizes[f"documents/{name}.parquet"],
                "compressed_example_bytes": sizes[f"examples/{name}.parquet"],
                "local_access_status": "observed_development"
                if name == "iota"
                else "no_local_download_found; audit_not_global_proof",
            }
            for name in sorted(domains)
        },
        "features": {name: info["dataset_info"]["features"] for name, info in infos.items()},
        "scope": (
            "public metadata only; head equals pinned revision; "
            "counts are not audited independent groups"
        ),
        "new_query_rows_read": False,
        "new_labels_read": False,
        "new_model_inference": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = [
        "tempo_dataset_metadata",
        "tempo_code_head",
        "timelyrag_code_head",
        *[f"tempo_{x}_info" for x in ("examples", "documents", "steps")],
    ]
    data = {n: json.loads((args.inputs / f"{n}.json").read_text()) for n in names}
    if data["tempo_code_head"]["sha"] != CODE_REVISION:
        raise ValueError("TEMPO code revision changed")
    result = summarize(
        data["tempo_dataset_metadata"],
        {c: data[f"tempo_{c}_info"] for c in ("examples", "documents", "steps")},
    )
    result.update(
        stage="NC0_METADATA",
        captured_utc=datetime.now(UTC).isoformat(),
        code_revision=CODE_REVISION,
        timelyrag_code_revision=data["timelyrag_code_head"]["sha"],
        snapshot_sha256={n: sha256_file(args.inputs / f"{n}.json") for n in names},
        local_tempo_files=sorted(str(p) for p in Path("data/raw/tempo").rglob("*.parquet")),
        metadata_endpoints={
            "dataset": "https://huggingface.co/api/datasets/tempo26/Tempo?blobs=true",
            "config_info": "https://datasets-server.huggingface.co/info?dataset=tempo26/Tempo&config={examples,documents,steps}",
            "tempo_code": "https://api.github.com/repos/tempo-bench/Tempo/commits/main",
            "timelyrag_code": "https://api.github.com/repos/kaist-dmlab/TimelyRAG/commits/main",
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("Metadata-only domain counts:", {k: v["queries"] for k, v in result["domains"].items()})


if __name__ == "__main__":
    main()
