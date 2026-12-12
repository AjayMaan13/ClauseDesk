"""Turn a file into text pages plus validated access metadata.

Every file needs metadata saying who may read it (allowed_roles). For .md and
.txt files it sits at the top of the file between two "---" lines (front
matter). PDFs cannot hold that, so it goes in a side file: leave.pdf.yaml.
"""

from dataclasses import dataclass
from io import BytesIO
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


def _read_pdf(path: Path) -> tuple[Metadata, list[Page]]:
    metadata = _metadata(_sidecar(path), path.name)
    pages = [
        Page(number, page.extract_text() or "")
        for number, page in enumerate(PdfReader(path).pages, start=1)
    ]
    return metadata, pages


def _read_text_file(path: Path) -> tuple[Metadata, list[Page]]:
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    front_matter, body = _split_front_matter(text)
    if front_matter is None:
        front_matter = _sidecar(path)  # allow a side file here too
    return _metadata(front_matter, path.name), [Page(None, body)]


def parse_file(path: Path, source_path: str) -> ParsedDocument:
    """Read one file. Raises IngestError if it cannot be stored safely."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestError(f"{path.name}: unsupported file type")

    try:
        metadata, pages = _read_pdf(path) if suffix == ".pdf" else _read_text_file(path)
    except (UnicodeDecodeError, PyPdfError) as error:
        raise IngestError(f"{path.name}: cannot read: {error}") from error

    if not any(page.text.strip() for page in pages):
        raise IngestError(f"{path.name}: no text found")

    return ParsedDocument(source_path, metadata, pages, markdown=suffix == ".md")


MAX_UPLOAD_PAGES = 300


def parse_upload(filename: str, data: bytes, source_path: str, metadata: Metadata) -> ParsedDocument:
    """Read an uploaded contract. Unlike parse_file, the metadata is supplied by
    the server (who may read it is NOT the uploader's choice), and nothing is read
    from the file but its text."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestError("unsupported file type (use .pdf, .txt or .md)")

    try:
        if suffix == ".pdf":
            reader = PdfReader(BytesIO(data))
            if len(reader.pages) > MAX_UPLOAD_PAGES:
                raise IngestError(f"more than {MAX_UPLOAD_PAGES} pages")
            pages = [Page(n, page.extract_text() or "") for n, page in enumerate(reader.pages, 1)]
        else:
            pages = [Page(None, data.decode("utf-8-sig").replace("\r\n", "\n"))]
    except IngestError:
        raise
    except Exception as error:  # an upload is untrusted: any failure to read it means "reject"
        raise IngestError(f"cannot read the file: {type(error).__name__}") from error

    if not any(page.text.strip() for page in pages):
        raise IngestError("no text found in the file")
    return ParsedDocument(source_path, metadata, pages, markdown=False)
