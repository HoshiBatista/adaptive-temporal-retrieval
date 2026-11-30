"""Other TimelyRAG domains in the pinned archive, read without extraction or download.

Company Policies remains the development domain. The other three domains are reserved for
transfer evaluation: they may be audited for schema and overlap, but no model may be run on
them before the transfer protocol is frozen.
"""

import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from temporalproof.data.source import MAX_MEMBER_BYTES, MEMBER, verify_archive
from temporalproof.data.timelyqa import DatasetError, QueryRecord, iter_records

DOMAINS = {
    "company_policies": MEMBER,
    "university": "timelyrag_university_dataset_v2.jsonl",
    "terms_of_service": "timelyrag_terms_of_service_dataset_v2.jsonl",
    "law": "timelyrag_law_dataset_v2.jsonl",
}
TRANSFER_DOMAINS = ("university", "terms_of_service", "law")


def _open_member(archive: zipfile.ZipFile, domain: str):
    if domain not in DOMAINS:
        raise DatasetError(f"unknown TimelyRAG domain: {domain}")
    info = archive.getinfo(DOMAINS[domain])
    if info.file_size > MAX_MEMBER_BYTES:
        raise DatasetError("JSONL member exceeds size limit")
    return info, io.TextIOWrapper(archive.open(info), encoding="utf-8")


def raw_schema(path: Path, domain: str) -> dict:
    """Top-level and document key/type counts, independent of the strict adapter."""
    verify_archive(path)
    records, documents = Counter(), Counter()
    lines = parse_errors = 0
    with zipfile.ZipFile(path) as archive:
        info, text = _open_member(archive, domain)
        with text:
            for line in text:
                if not line.strip():
                    continue
                lines += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    parse_errors += 1
                    continue
                records.update(f"{k}:{type(v).__name__}" for k, v in row.items())
                for doc in row.get("docs_ko", []) if isinstance(row, dict) else []:
                    if isinstance(doc, dict):
                        documents.update(f"{k}:{type(v).__name__}" for k, v in doc.items())
    return {
        "member": info.filename,
        "member_bytes": info.file_size,
        "nonempty_lines": lines,
        "json_parse_errors": parse_errors,
        "record_key_types": dict(sorted(records.items())),
        "document_key_types": dict(sorted(documents.items())),
    }


# Documented, domain-specific removals applied before the strict adapter. Law has an
# undocumented string `doc_id` on 10 of 30,000 passages; `global_doc_id` stays the key.
DROPPED_DOCUMENT_FIELDS = {"law": ("doc_id",)}


def load_domain_records(path: Path, domain: str) -> list[QueryRecord]:
    """Strict typed records for one domain; the adapter rejects unknown fields."""
    return load_domain_records_with_report(path, domain)[0]


def records_from_text(text, dropped: tuple[str, ...]) -> tuple[list[QueryRecord], dict]:
    """Remove listed document fields (counted), then apply the strict adapter."""
    if not dropped:
        return list(iter_records(text)), {"dropped_document_fields": {}}
    removed: Counter[str] = Counter()
    lines = []
    for line in text:
        if not line.strip():
            continue
        row = json.loads(line)
        for doc in row.get("docs_ko", []):
            for field in dropped:
                if field in doc:
                    del doc[field]
                    removed[field] += 1
        lines.append(json.dumps(row, ensure_ascii=False))
    records = list(iter_records(io.StringIO("\n".join(lines) + "\n")))
    return records, {"dropped_document_fields": dict(removed)}


def load_domain_records_with_report(path: Path, domain: str) -> tuple[list[QueryRecord], dict]:
    verify_archive(path)
    with zipfile.ZipFile(path) as archive:
        _, text = _open_member(archive, domain)
        with text:
            return records_from_text(text, DROPPED_DOCUMENT_FIELDS.get(domain, ()))
