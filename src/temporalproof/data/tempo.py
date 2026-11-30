"""Pinned TEMPO Iota input boundary; raw benchmark text is never exported."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from temporalproof.data.source import sha256_file

DATA_REVISION = "1dba7027d0afa628993c6dd794e9b68c657a6fac"
CODE_REVISION = "8731487254e0988eaf2ca4ae3e93ff587fec64d0"
ROOT = Path("data/raw/tempo") / DATA_REVISION
PINS = {
    "documents/iota.parquet": ("ca69f1f551ecf7262ee5bf164504a8fef97b52c96499ba6480bc7a461f8db9c3"),
    "examples/iota.parquet": ("79eb29454ed69c746eceb508d6f00a0b07fd89d1dce12ee13ade7d86ab26705c"),
    "steps/iota.parquet": ("6157ff9e1eac873f4b73efc3997c24e792d5a2180039b7c9e41e323c54f42112"),
    "README.md": "c8b2e144da29374af41b1eb0828600184aca71410af9e470c2d2ac70ecff2270",
}


class TempoDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    content: str = Field(min_length=1)


class TempoExample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    gold_ids: list[StrictStr] = Field(min_length=1)
    gold_answers: list[StrictStr]
    negative_ids: list[StrictStr]

    @model_validator(mode="after")
    def validate_judgments(self):
        if any(not value for value in [*self.gold_ids, *self.negative_ids]):
            raise ValueError("empty TEMPO judgment ID")
        if (
            len(set(self.gold_ids)) != len(self.gold_ids)
            or len(set(self.negative_ids)) != len(self.negative_ids)
            or set(self.gold_ids) & set(self.negative_ids)
        ):
            raise ValueError("duplicate or overlapping TEMPO judgment IDs")
        return self


def validate_corpus(documents, examples):
    ids = {d.id for d in documents}
    if not documents or len(ids) != len(documents):
        raise ValueError("TEMPO documents must have unique IDs")
    if not examples or len({e.id for e in examples}) != len(examples):
        raise ValueError("TEMPO queries must have unique IDs")
    for query in examples:
        if not set(query.gold_ids) <= ids:
            raise ValueError("TEMPO positive ID absent from corpus")
        if not (set(query.negative_ids) - {"N/A"}) <= ids:
            raise ValueError("TEMPO exclusion ID absent from corpus")


def load_iota(root=ROOT):
    for name, digest in PINS.items():
        if sha256_file(root / name) != digest:
            raise ValueError("TEMPO data checksum mismatch")
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ValueError("Parquet reader required; use the installed tracking extra") from None
    documents = [
        TempoDocument.model_validate(r)
        for r in pq.read_table(root / "documents/iota.parquet").to_pylist()
    ]
    examples = [
        TempoExample.model_validate(r)
        for r in pq.read_table(root / "examples/iota.parquet").to_pylist()
    ]
    steps = pq.read_table(root / "steps/iota.parquet").to_pylist()
    validate_corpus(documents, examples)
    return documents, examples, steps


def masked_ranking(ranking, excluded):
    """Offline benchmark-mask diagnostic; never a routing feature or primary pool."""
    return [doc_id for doc_id in ranking if doc_id not in excluded]
