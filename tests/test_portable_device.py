from types import SimpleNamespace

import pytest

from temporalproof.data.timelyqa import DatasetError
from temporalproof.retrieval.portable_device import prepare_device, release_device_cache


def fake_torch(cuda=True, mps=False):
    calls = []
    torch = SimpleNamespace(
        manual_seed=lambda seed: calls.append(("seed", seed)),
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: mps),
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True),
        ),
        cuda=SimpleNamespace(
            is_available=lambda: cuda, empty_cache=lambda: calls.append("cuda_cache")
        ),
        mps=SimpleNamespace(empty_cache=lambda: calls.append("mps_cache")),
    )
    return torch, calls


def test_cuda_explicit_check_seed_precision_and_cache():
    torch, calls = fake_torch()
    prepare_device(torch, "cuda", 1729)
    assert calls == [("seed", 1729)]
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    release_device_cache(torch, "cuda")
    assert calls[-1] == "cuda_cache"


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_missing_accelerator_never_silently_falls_back(device):
    torch, calls = fake_torch(cuda=False, mps=False)
    with pytest.raises(DatasetError, match="unavailable"):
        prepare_device(torch, device, 1729)
    assert calls == []


def test_cpu_keeps_prior_precision_and_does_not_call_accelerator_cache():
    torch, calls = fake_torch(cuda=False)
    prepare_device(torch, "cpu", 3)
    release_device_cache(torch, "cpu")
    assert calls == [("seed", 3)]
    assert torch.backends.cuda.matmul.allow_tf32


def test_unknown_device_rejected_before_model_loading():
    torch, calls = fake_torch()
    with pytest.raises(ValueError):
        prepare_device(torch, "auto", 1729)
    assert calls == []
