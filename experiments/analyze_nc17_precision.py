"""Sensitivity to a nonzero true quality loss; never choose a margin from outcomes."""

import json
import math
from pathlib import Path
from statistics import NormalDist

from temporalproof.data.source import sha256_file


def required_groups(sd, margin, mean_delta):
    if not all(math.isfinite(x) for x in (sd, margin, mean_delta)) or sd <= 0 or margin <= 0:
        raise ValueError("finite positive SD/margin required")
    distance = margin + mean_delta
    if distance <= 0:
        return None
    z = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.8)
    return max(2, math.ceil((z * sd / distance) ** 2))


if __name__ == "__main__":
    path = Path("experiments/results/nc17_precision_v1.json")
    pilot = json.loads(path.read_text())["planning"]
    result = {
        "pilot_sha256": sha256_file(path),
        "analysis_sha256": sha256_file(Path(__file__)),
        "assumed_true_effect": pilot["pilot_mean_quality_minus_full"],
        "sensitivity": {
            str(e): required_groups(
                pilot["effective_group_sd_for_planning"], e, pilot["pilot_mean_quality_minus_full"]
            )
            for e in (0.0025, 0.005, 0.01, 0.02)
        },
        "selected_margin": None,
        "confirmatory_test_executed": False,
        "warning": (
            "When assumed loss reaches the margin, more queries cannot establish NI. "
            "No population transfer guarantee."
        ),
    }
    with Path("experiments/results/nc17_precision_sensitivity_v1.json").open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["sensitivity"]))
