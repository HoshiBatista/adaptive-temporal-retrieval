"""Explicit accelerator checks shared by portable research model adapters."""

from temporalproof.data.timelyqa import DatasetError

DEVICES = ("mps", "cpu", "cuda")


def prepare_device(torch, device: str, seed: int) -> None:
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise DatasetError("MPS unavailable; refusing an unreported CPU fallback")
    if device == "cuda" and not torch.cuda.is_available():
        raise DatasetError("CUDA unavailable; refusing an unreported CPU fallback")
    torch.manual_seed(seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def release_device_cache(torch, device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def device_profile(torch, device: str) -> dict:
    profile = {"device": device, "torch": torch.__version__, "dtype": "float32"}
    if device == "cuda":
        profile.update(
            gpu=torch.cuda.get_device_name(),
            cuda_runtime=torch.version.cuda,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            memory_scope="PyTorch process peaks; includes training/inference in this run",
        )
    return profile
