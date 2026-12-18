"""Frozen semantic-feature/risk-target development diagnostic on NC9 held-out teachers."""

import json
from pathlib import Path

import numpy as np
import run_nc9_matched_steps as nc9
from nc9_analysis import contrast

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.routing.utility import feature_columns, feature_values


def policies(manual, embeddings, gains, train, score):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    a = imputer.fit_transform(manual[train])
    b = imputer.transform(manual[score])
    pca = PCA(n_components=min(32, len(train), embeddings.shape[1]), svd_solver="full")
    e = pca.fit_transform(embeddings[train])
    f = pca.transform(embeddings[score])
    targets = {
        "gain": gains[train].mean(axis=1),
        "risk": (gains[train] + np.minimum(gains[train], 0)).mean(axis=1),
    }
    out = {}
    for kind, x, y in (
        ("manual", a, b),
        ("semantic", np.column_stack([a, e]), np.column_stack([b, f])),
    ):
        scale = StandardScaler().fit(x)
        for target, values in targets.items():
            model = Ridge(alpha=1).fit(scale.transform(x), values)
            out[f"{kind}_{target}"] = model.predict(scale.transform(y)) > 0
    return out


def main():
    from temporalproof.retrieval.portable_encoder import PortableE5

    plan = json.loads(nc9.PLAN.read_text())
    original = nc9.old.reference()
    root = Path("artifacts/nc10_router_v2")
    root.mkdir(exist_ok=False)
    model_path = nc9.old.REFERENCE / "r2b_checkpoint"
    if sha256_file(model_path / "model.safetensors") != original["r2b_checkpoint_sha256"]:
        raise ValueError("encoder drift")
    ids = plan["score_ids"]
    records = {r.index: r for r in nc9.nf.load_archive_records(nc9.nf.DEFAULT_ARCHIVE)}
    model = PortableE5(weights=model_path, device="cuda", seed=1729)
    embeddings = model.encode(
        [records[q].query_ko for q in ids], kind="query", max_length=128, batch_size=64
    )
    np.save(root / "query_embeddings.npy", embeddings)
    baseline = {r["query_id"]: r for r in nc9.nf.read_rows(nc9.old.REFERENCE / "outcomes.jsonl")}
    features = {
        r["query_id"]: r["features"]
        for r in nc9.nf.read_rows(nc9.old.REFERENCE / "predictions.jsonl")
    }
    fast = np.array([baseline[q]["quality"]["fast"]["ndcg_at_10"] for q in ids])
    arms = []
    for seed in (1729, 1730, 1731):
        rows, _ = nc9.verify_checkpoint(
            f"n1241_seed{seed}",
            388,
            json.loads((nc9.ROOT / "frozen_inputs.json").read_text())["source"],
        )
        if [r["query_id"] for r in rows] != ids:
            raise ValueError("teacher coverage")
        arms.append([r["ndcg_at_10"] for r in rows])
    gains = np.array(arms).T - fast[:, None]
    train = [ids.index(q) for q in plan["router_train_ids"]]
    score = [ids.index(q) for q in plan["router_score_ids"]]
    decisions = policies(
        feature_values([features[q] for q in ids], feature_columns("full")),
        embeddings,
        gains,
        train,
        score,
    )
    write_new(root / "decisions.json", {k: v.tolist() for k, v in decisions.items()})
    quality = {k: fast[score] + v * gains[score].mean(axis=1) for k, v in decisions.items()}
    groups = [str(plan["group_of"][str(ids[i])]) for i in score]
    pairs = [
        ("semantic_gain", "manual_gain"),
        ("semantic_risk", "manual_risk"),
        ("manual_risk", "manual_gain"),
        ("semantic_risk", "semantic_gain"),
    ]
    write_new(
        Path("experiments/results/nc10_router_v1.json"),
        {
            "scope": "previously observed NC9 development split; not external confirmation",
            "protocol_sha256": sha256_file(Path("docs/nc10_protocol.md")),
            "embeddings_sha256": sha256_file(root / "query_embeddings.npy"),
            "decisions_sha256": sha256_file(root / "decisions.json"),
            "train_queries": len(train),
            "score_queries": len(score),
            "primary_family": {
                f"{a}_minus_{b}": contrast(quality[a], quality[b], groups, 4) for a, b in pairs
            },
            "policies": {
                k: {
                    "ndcg_at_10": float(quality[k].mean()),
                    "deep_fraction": float(v.mean()),
                    "loss_gt_05_fraction": float(((quality[k] - fast[score]) < -0.05).mean()),
                    "same_rate_random_expected_ndcg": float(
                        (fast[score] + v.mean() * gains[score].mean(axis=1)).mean()
                    ),
                }
                for k, v in decisions.items()
            },
            "hardware": nc9.nf.device_profile(model.torch, "cuda"),
            "native_valid_time_established": False,
            "latency_measured": False,
        },
    )


if __name__ == "__main__":
    main()
