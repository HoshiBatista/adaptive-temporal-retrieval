"""Label-free outer holdout and inner cross-fitting boundaries for router targets."""

import hashlib
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest


class NestedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    seed: int = 1729
    device: str = "cuda"
    outer_splits: int = Field(5, ge=2)
    inner_splits: int = Field(4, ge=2)
    outer_fold_index: int = Field(0, ge=0)
    r2b_config: str
    r3_config: str
    r2b_sha256: str
    r3_sha256: str
    split_sha256: str
    plan: str
    plan_sha256: str
    alpha: float = Field(0.25, ge=0, le=1)
    tau: float = Field(0.5, gt=0, le=1)
    family_depth: int = 100
    touch_top: int = 10
    min_family_size: int = 2
    budgets: tuple[float, ...] = (0.1, 0.25, 0.5)
    primary_budget: float = 0.25
    ridge_alpha: float = Field(1.0, gt=0)
    logistic_c: float = Field(1.0, gt=0)
    bootstrap_samples: int = Field(5000, ge=100)
    root: str

    @model_validator(mode="after")
    def valid_budgets_and_depth(self):
        if (
            self.outer_fold_index >= self.outer_splits
            or not self.budgets
            or list(self.budgets) != sorted(set(self.budgets))
            or not all(0 < b < 1 for b in self.budgets)
            or self.primary_budget not in self.budgets
            or not 1 <= self.touch_top <= self.family_depth
            or not 2 <= self.min_family_size <= self.family_depth
        ):
            raise ValueError("invalid frozen routing budgets/depth")
        return self


def make_plan(groups, *, seed=1729, outer_splits=5, inner_splits=4, outer_fold_index=0):
    from sklearn.model_selection import GroupKFold

    flat = [q for group in groups for q in group]
    if len(flat) != len(set(flat)) or any(not group for group in groups):
        raise ValueError("query groups must be nonempty and disjoint")
    ids = np.array(sorted(flat))
    group_of = {q: min(group) for group in groups for q in group}
    labels = np.array([group_of[q] for q in ids])
    outer = GroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    if not 0 <= outer_fold_index < outer_splits:
        raise ValueError("outer fold index out of range")
    fit, held = list(outer.split(np.zeros((len(ids), 1)), groups=labels))[outer_fold_index]
    meta_ids = ids[fit]
    folds = []
    inner = GroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    for number, (train, test) in enumerate(
        inner.split(np.zeros((len(fit), 1)), groups=labels[fit])
    ):
        folds.append(
            {
                "name": f"inner{number}",
                "fit_ids": meta_ids[train].tolist(),
                "score_ids": meta_ids[test].tolist(),
            }
        )
    folds.append({"name": "outer", "fit_ids": meta_ids.tolist(), "score_ids": ids[held].tolist()})
    plan = {
        "seed": seed,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "train_ids": ids.tolist(),
        "router_fit_ids": meta_ids.tolist(),
        "outer_ids": ids[held].tolist(),
        "group_of": {str(q): group_of[q] for q in ids.tolist()},
        "folds": folds,
        "history": "Historically observed train; procedural holdout for this experiment",
    }
    if outer_fold_index:
        plan["outer_fold_index"] = outer_fold_index
    validate_plan(plan)
    return plan


def validate_plan(plan):
    train = set(plan["train_ids"])
    meta = set(plan["router_fit_ids"])
    outer = set(plan["outer_ids"])
    if (
        len(train) != len(plan["train_ids"])
        or len(meta) != len(plan["router_fit_ids"])
        or len(outer) != len(plan["outer_ids"])
        or not meta
        or not outer
        or meta & outer
        or meta | outer != train
    ):
        raise ValueError("invalid outer/meta partition")
    group = {int(q): value for q, value in plan["group_of"].items()}
    if set(group) != train:
        raise ValueError("group mapping incomplete")
    seen = []
    for fold in plan["folds"]:
        fit = set(fold["fit_ids"])
        score = set(fold["score_ids"])
        if (
            len(fit) != len(fold["fit_ids"])
            or len(score) != len(fold["score_ids"])
            or not fit
            or not score
            or not (fit | score) <= train
            or fit & score
            or {group[q] for q in fit} & {group[q] for q in score}
        ):
            raise ValueError("fit/score query or group leakage")
        if fold["name"] == "outer":
            if fit != meta or score != outer:
                raise ValueError("outer fold changed")
        else:
            if fit | score != meta or (fit | score) & outer:
                raise ValueError("outer contamination in inner fold")
            seen.extend(score)
    if len(seen) != len(set(seen)) or set(seen) != meta:
        raise ValueError("inner outcomes must cover router-fit queries exactly once")
    expected = {f"inner{i}" for i in range(plan["inner_splits"])} | {"outer"}
    if len(plan["folds"]) != len(expected) or {f["name"] for f in plan["folds"]} != expected:
        raise ValueError("fold names/count changed")


def restricted_gold(records_by_id, fit_ids):
    """The training loop receives a qrel map containing fit queries only."""
    return {q: set(records_by_id[q].gold_docs_final_global) for q in fit_ids}


def load_plan(config):
    for path, expected in [
        (DEFAULT_SPLIT, config.split_sha256),
        (Path(config.plan), config.plan_sha256),
        (Path(config.r2b_config), config.r2b_sha256),
        (Path(config.r3_config), config.r3_sha256),
    ]:
        if sha256_file(path) != expected:
            raise ValueError("frozen input changed: " + str(path))
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    plan = json.loads(Path(config.plan).read_text())
    validate_plan(plan)
    regenerated = make_plan(
        split.groups["train"],
        seed=config.seed,
        outer_splits=config.outer_splits,
        inner_splits=config.inner_splits,
        outer_fold_index=config.outer_fold_index,
    )
    if plan != regenerated or set(plan["train_ids"]) != set(split.query_ids("train")):
        raise ValueError("plan is not the fixed train-only group partition")
    return plan


def ids_digest(ids):
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
