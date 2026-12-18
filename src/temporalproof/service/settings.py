"""Service settings from `TP_*` environment variables, validated once at startup."""

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from temporalproof.data.domains import TRANSFER_DOMAINS
from temporalproof.data.source import DEFAULT_ARCHIVE
from temporalproof.data.splits import DEFAULT_SPLIT

COMPANY = "company_policies"
DOMAINS = (COMPANY, *TRANSFER_DOMAINS)


class ServiceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    archive: Path = DEFAULT_ARCHIVE
    split: Path = DEFAULT_SPLIT
    domains: tuple[str, ...] = (COMPANY,)
    r2b_run: Path | None = Path("artifacts/r2b/full_v3")
    r3_run: Path | None = Path("artifacts/r3/full_v1")
    device: str = "cpu"
    cache_dir: Path = Path("artifacts/service_cache")
    pipeline_manifest: Path | None = None
    results_dir: Path = Path("experiments/results")
    cors_origins: tuple[str, ...] = ()
    db_url: str | None = "sqlite:///artifacts/kb/kb.sqlite3"  # None disables /api/kb
    examples_per_category: int = Field(8, ge=1, le=50)

    @field_validator("domains")
    @classmethod
    def known_domains(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = set(value) - set(DOMAINS)
        if not value or unknown:
            raise ValueError(f"domains must be a nonempty subset of {DOMAINS}")
        return value

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "ServiceSettings":
        env = os.environ if environ is None else environ

        def path(name: str) -> Path | None:
            value = env.get(name)
            return None if value in ("", "none") else Path(value)

        values: dict = {}
        for field, name in (
            ("archive", "TP_ARCHIVE"),
            ("split", "TP_SPLIT"),
            ("cache_dir", "TP_CACHE_DIR"),
            ("results_dir", "TP_RESULTS_DIR"),
            ("device", "TP_DEVICE"),
        ):
            if name in env:
                values[field] = env[name]
        if "TP_DB_URL" in env:
            values["db_url"] = env["TP_DB_URL"] if env["TP_DB_URL"] not in ("", "none") else None
        for field, name in (
            ("r2b_run", "TP_R2B_RUN"),
            ("r3_run", "TP_R3_RUN"),
            ("pipeline_manifest", "TP_PIPELINE_MANIFEST"),
        ):
            if name in env:
                values[field] = path(name)
        for field, name in (("domains", "TP_DOMAINS"), ("cors_origins", "TP_CORS_ORIGINS")):
            if env.get(name):
                values[field] = tuple(x.strip() for x in env[name].split(",") if x.strip())
        return cls(**values)
