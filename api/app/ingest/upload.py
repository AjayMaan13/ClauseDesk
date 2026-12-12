"""Store a contract that a user uploaded, so it can be reviewed.

An upload is untrusted, so the checks are strict:
  * type: only .pdf, .txt, .md
  * size: at most 5 MB, and at most 400 chunks (which also bounds the embedding cost)
  * who may read it is decided HERE (legal and procurement), never by the uploader
  * the title is cleaned, because it is later shown to a model and to other users
"""

import re
from pathlib import Path
from uuid import uuid4

from app.ingest import chunk as chunker
from app.ingest.parse import IngestError, Metadata, parse_upload
from app.ingest.pipeline import Summary, ingest_document

MAX_UPLOAD_BYTES = 5_000_000
MAX_CHUNKS = 400
CONTRACT_ROLES = ["legal", "procurement"]  # same as the CUAD contracts


def clean_title(filename: str) -> str:
    """The file name without its extension, keeping only plain characters."""
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9 ._()-]", "", stem).strip()
    return cleaned[:80] or "Uploaded contract"


def ingest_upload(conn, filename: str, data: bytes, embedder, synthetic: bool = False) -> int:
    """Parse, chunk, embed and store an uploaded contract. Returns its document id.
    Raises IngestError with a message that is safe to show the user.

    synthetic=True marks a made-up contract (our test contracts). Only those, and
    public ones, may be sent through the batch service."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise IngestError("the file is larger than 5 MB")

    title = clean_title(filename)
    metadata = Metadata(
        title=title,
        doc_type="contract",
        department="legal",
        allowed_roles=CONTRACT_ROLES,
        synthetic=synthetic,
    )
    folder = "synthetic" if synthetic else "uploads"
    source_path = f"{folder}/{uuid4().hex}"  # unique, so two uploads never overwrite each other
    document = parse_upload(filename, data, source_path, metadata)

    if len(chunker.chunk(document.pages)) > MAX_CHUNKS:
        raise IngestError("the contract is too long to review")

    ingest_document(conn, document, embedder, Summary())
    (document_id,) = conn.execute(
        "SELECT id FROM documents WHERE source_path = %s", (source_path,)
    ).fetchone()
    return document_id
