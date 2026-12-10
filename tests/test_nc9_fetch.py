import hashlib
import importlib.util
import io

import pytest

SPEC = importlib.util.spec_from_file_location("nc9_fetch", "experiments/fetch_nc9_tempo.py")
fetcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetcher)


def item(data=b"parquet"):
    return {
        "path": "documents/history.parquet",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": "https://huggingface.co/datasets/tempo26/Tempo/resolve/pin/documents/history.parquet",
    }


def test_pinned_download_reuses_verified_data_without_network(tmp_path):
    assert (
        fetcher.fetch(item(), "pin", tmp_path, lambda *a, **k: io.BytesIO(b"parquet"))
        == "downloaded"
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("network must not be used")

    assert fetcher.fetch(item(), "pin", tmp_path, forbidden) == "reused"


def test_download_bounds_and_wrong_hash_preserve_partials(tmp_path):
    with pytest.raises(ValueError, match="byte limit"):
        fetcher.fetch(item(), "pin", tmp_path, lambda *a, **k: io.BytesIO(b"too-long-data"))
    assert not (tmp_path / "documents/history.parquet").exists()
    assert (tmp_path / "documents/history.parquet.part").exists()
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="hash mismatch"):
        fetcher.fetch(item(), "pin", other, lambda *a, **k: io.BytesIO(b"garbage"))


def test_rejects_escaping_paths_and_unpinned_url():
    for key, value in (("path", "../secrets"), ("url", "https://example.com/data")):
        bad = item() | {key: value}
        with pytest.raises(ValueError):
            fetcher.checked_item(bad, "pin")
