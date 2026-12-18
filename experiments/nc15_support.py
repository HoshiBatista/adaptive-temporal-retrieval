"""Label-free query-support guard; research pilot, not a deployed service policy."""

import hashlib
import re
import unicodedata
from collections import Counter

import numpy as np


def signature(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    text = re.sub(r"\d+", "#", text)
    return {text[i : i + 3] for i in range(len(text) - 2)}


def support(text, vocabulary):
    grams = signature(text)
    return len(grams & vocabulary) / len(grams) if grams else 0.0


def script_counts(text):
    return Counter(unicodedata.name(c, "UNKNOWN").split()[0] for c in text if c.isalpha())


def fit_guard(queries, groups):
    """Accept only explicitly provided training query text and label-free groups."""
    if not queries or set(queries) != set(groups):
        raise ValueError("queries and training groups must match")
    calibration = {
        q
        for q, g in groups.items()
        if int(hashlib.sha256(f"1729:nc15:{g}".encode()).hexdigest(), 16) % 5 == 0
    }
    fit_ids = set(queries) - calibration
    if not fit_ids or not calibration:
        raise ValueError("nonempty fit and independent calibration groups required")
    vocabulary = set().union(*(signature(queries[q]) for q in fit_ids))
    if not vocabulary:
        raise ValueError("nonempty fit vocabulary required")
    scores = [support(queries[q], vocabulary) for q in sorted(calibration)]
    threshold = float(np.quantile(scores, 0.05, method="lower"))
    if threshold <= 0:
        raise ValueError("zero threshold cannot identify unsupported queries")
    scripts = Counter()
    for q in fit_ids:
        scripts.update(script_counts(queries[q]))
    dominant = sorted(scripts, key=lambda s: (-scripts[s], s))[0]
    return {
        "fit_ids": sorted(fit_ids),
        "calibration_ids": sorted(calibration),
        "vocabulary": sorted(vocabulary),
        "threshold": threshold,
        "dominant_script": dominant,
        "calibration_quantile": 0.05,
    }


def decide(text, model):
    score = support(text, set(model["vocabulary"]))
    counts = script_counts(text)
    return {
        "support": score,
        "tuned": bool(signature(text)) and score >= model["threshold"],
        "script_tuned": counts[model["dominant_script"]] > sum(counts.values()) / 2,
    }
