"""Store parsed documents as chunks with vectors."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from app.ingest import chunk as chunker
from app.ingest.parse import SUPPORTED, IngestError, ParsedDocument, parse_file


@dataclass
class Summary:
    ingested: int = 0
    skipped: int = 0
    chunks: int = 0
    failed: list[str] = field(default_factory=list)


def _content_hash(document: ParsedDocument, model: str) -> str:
    """Anything that should force a re-ingest goes in here."""
    material = [
        chunker.VERSION,
        model,
        document.metadata.model_dump(mode="json"),
        [(page.number, page.text) for page in document.pages],
    ]
    return hashlib.sha256(json.dumps(material).encode("utf-8")).hexdigest()


def _embedding_input(document: ParsedDocument, piece: chunker.Chunk) -> str:
    # Title and section give a short chunk its context.
    parts = [document.metadata.title, piece.section, piece.content]
    return "\n".join(part for part in parts if part)


def ingest_document(conn, document: ParsedDocument, embedder, summary: Summary) -> None:
    digest = _content_hash(document, embedder.model)
    stored = conn.execute(
        "SELECT content_hash FROM documents WHERE source_path = %s",
        (document.source_path,),
    ).fetchone()
    if stored and stored[0] == digest:
        summary.skipped += 1
        return

    pieces = chunker.chunk(document.pages, markdown=document.markdown)
    # Embed before the transaction, so no transaction waits on the network.
    vectors = embedder.embed([_embedding_input(document, piece) for piece in pieces])
    meta = document.metadata

    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE source_path = %s", (document.source_path,))
        (document_id,) = conn.execute(
            "INSERT INTO documents (source_path, title, doc_type, department,"
            " allowed_roles, content_hash, is_synthetic)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                document.source_path,
                meta.title,
                meta.doc_type,
                meta.department,
                list(meta.allowed_roles),
                digest,
                meta.synthetic,
            ),
        ).fetchone()
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks (document_id, ordinal, section, page, content, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (document_id, ordinal, piece.section, piece.page, piece.content, vector)
                    for ordinal, (piece, vector) in enumerate(zip(pieces, vectors))
                ],
            )

    summary.ingested += 1
    summary.chunks += len(pieces)


def _files(root: Path) -> Iterator[tuple[Path, str]]:
    """Yield each file with a key that is the same on a laptop and in Docker."""
    root = root.resolve()
    paths = [root] if root.is_file() else sorted(root.rglob("*"))
    base = root.parent.parent if root.is_file() else root.parent
    for path in paths:
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path, path.relative_to(base).as_posix()


def ingest_path(conn, root: Path, embedder, summary: Summary | None = None) -> Summary:
    summary = summary or Summary()
    if not root.exists():
        summary.failed.append(f"{root}: not found")
        return summary

    for path, source_path in _files(root):
        try:
            document = parse_file(path, source_path)
        except IngestError as error:
            # Fail closed: an old copy may have wider access than the broken file meant.
            removed = conn.execute(
                "DELETE FROM documents WHERE source_path = %s", (source_path,)
            ).rowcount
            note = " (removed the stored copy)" if removed else ""
            summary.failed.append(f"{error}{note}")
            continue
        ingest_document(conn, document, embedder, summary)

    return summary
