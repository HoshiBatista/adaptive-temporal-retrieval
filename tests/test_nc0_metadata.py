import copy
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("nc0_meta", "experiments/audit_nc0_metadata.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def inputs():
    metadata = {
        "sha": module.DATA_REVISION,
        "cardData": {"license": "cc-by-4.0"},
        "siblings": [
            {"rfilename": f"{kind}/law.parquet", "size": 20} for kind in ("documents", "examples")
        ],
    }
    infos = {
        c: {
            "partial": False,
            "dataset_info": {
                "features": {"id": {"dtype": "string"}},
                "splits": {"law": {"num_examples": 35}},
            },
        }
        for c in ("examples", "documents", "steps")
    }
    return metadata, infos


def test_metadata_audit_does_not_read_query_rows():
    result = module.summarize(*inputs())
    assert result["domains"]["law"]["queries"] == 35
    assert result["new_labels_read"] is False
    assert result["new_query_rows_read"] is False


@pytest.mark.parametrize("bad", ["revision", "partial", "domains"])
def test_metadata_drift_is_rejected(bad):
    metadata, infos = copy.deepcopy(inputs())
    if bad == "revision":
        metadata["sha"] = "changed"
    elif bad == "partial":
        infos["examples"]["partial"] = True
    else:
        infos["steps"]["dataset_info"]["splits"] = {}
    with pytest.raises(ValueError):
        module.summarize(metadata, infos)


def test_public_counts_are_metadata_only_and_not_independent_group_claims():
    result = json.loads(Path("experiments/results/nc0_metadata_v1.json").read_text())
    assert sum(d["queries"] for d in result["domains"].values()) == 1730
    assert result["domains"]["law"]["queries"] == 35
    assert result["domains"]["iota"]["local_access_status"] == "observed_development"
    assert result["new_model_inference"] is False
