"""Turn a file into text pages plus validated access metadata."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED = {".md", ".txt", ".pdf"}

Role = Literal["procurement", "hr", "legal"]


class IngestError(Exception):
    """The file cannot be ingested as it is."""


class Metadata(BaseModel):
    # A misspelled key or role must fail loudly, not silently change who can read.
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    doc_type: str
    department: str
    allowed_roles: list[Role] = Field(min_length=1)
    synthetic: bool = False


@dataclass(frozen=True)
class Page:
    number: int | None  # None for files without pages
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    source_path: str  # stable key, e.g. "policies/leave-policy.md"
    metadata: Metadata
    pages: list[Page]
    markdown: bool = False


def _metadata(raw: str, where: str) -> Metadata:
    try:
        return Metadata.model_validate(yaml.safe_load(raw) or {})
    except (yaml.YAMLError, ValidationError) as error:
        raise IngestError(f"{where}: bad metadata: {error}") from error


def _split_front_matter(text: str) -> tuple[str | None, str]:
    lines = text.split("\n")
    if lines[0].strip() != "---":
        return None, text
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :])
    return None, text


def _sidecar(path: Path) -> str:
    """PDFs cannot hold front matter, so metadata sits in <name>.pdf.yaml."""
    sidecar = path.with_name(path.name + ".yaml")
    if not sidecar.is_file():
        raise IngestError(f"{path.name}: no front matter and no {sidecar.name}")
    return sidecar.read_text(encoding="utf-8")


def parse_file(path: Path, source_path: str) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestError(f"{path.name}: unsupported file type")

    try:
        if suffix == ".pdf":
            metadata = _metadata(_sidecar(path), path.name)
            pages = [
                Page(number, page.extract_text() or "")
                for number, page in enumerate(PdfReader(path).pages, start=1)
            ]
        else:
            text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            front, body = _split_front_matter(text)
            metadata = _metadata(front if front is not None else _sidecar(path), path.name)
            pages = [Page(None, body)]
    except (UnicodeDecodeError, PyPdfError) as error:
        raise IngestError(f"{path.name}: cannot read: {error}") from error

    if not any(page.text.strip() for page in pages):
        raise IngestError(f"{path.name}: no text found")

    return ParsedDocument(source_path, metadata, pages, markdown=suffix == ".md")
