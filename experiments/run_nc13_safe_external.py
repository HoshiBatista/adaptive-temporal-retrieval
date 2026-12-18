"""Resource-only recovery; original FP32 inputs/batches/weights and validated caches."""

import json
from pathlib import Path

import run_nc13_external as original

from temporalproof.data.source import sha256_file

ROOT = Path("artifacts/nc13_external_safe_v1")
ORIGIN = Path("artifacts/nc13_external_resume_v1")


def main():
    import temporalproof.retrieval.portable_encoder as pe

    profile = json.loads(Path("experiments/results/nc13_allocator_profile_v1.json").read_text())
    measured = profile["modes"]["empty_cache"].get("measurement")
    if not measured or measured["documents"] != 4096 or not measured["bitwise_equal"]:
        raise ValueError("full-block resource policy has not passed cache parity")
    if measured["profile"]["peak_reserved_bytes"] > 4 * 1024**3:
        raise ValueError("pilot cache-reservation bound failed")
    frozen = json.loads((ORIGIN / "frozen_inputs.json").read_text())
    for path, digest in frozen["hashes"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("imported original execution source drift")

    class ReleasedE5(pe.PortableE5):
        def embed(self, texts, **kwargs):
            value = super().embed(texts, **kwargs)
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()
            return value

    pe.PortableE5 = ReleasedE5
    original.ROOT, original.ORIGIN = ROOT, ORIGIN
    base_main = original.runner.main

    def configured_main():
        original.runner.ROOT = ROOT
        original.runner.NAME = "nc13r"
        original.runner.ENTRYPOINT = Path(__file__)
        original.runner.PROTOCOL = Path("docs/nc13_safe_continuation_protocol.md")
        original.runner.VARIANT = {
            "pair_truncation": "longest_first",
            "pair_max_tokens": 384,
            "continuation_of": str(ORIGIN),
            "numerical_recipe_changed": False,
            "encoder_batch_size": 64,
            "ce_batch_size": 64,
            "e5_allocator_policy": "release_unused_cache_after_each_embed",
            "allocator_pilot_sha256": sha256_file(
                Path("experiments/results/nc13_allocator_profile_v1.json")
            ),
            "history_reused_after_hash_validation": True,
        }
        return base_main()

    original.runner.main = configured_main
    original.main()


if __name__ == "__main__":
    main()
