"""Split a document by heading, then pack paragraphs into chunks."""

import re
from dataclasses import dataclass

from app.ingest.parse import Page

# Part of the skip hash: bump it when chunking changes so files are re-ingested.
VERSION = "2"
MAX_CHARS = 1500

MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
# Contract headings such as "ARTICLE IV", "12. TERMINATION" or "3.2 Payment Terms"
CONTRACT_HEADING = re.compile(
    r"^\s*(?:(?:ARTICLE|SECTION)\s+[0-9IVXL]+\b.{0,80}"
    r"|\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Za-z ,&/'-]{2,60}\.?)\s*$"
)


@dataclass(frozen=True)
class Chunk:
    section: str | None
    page: int | None
    content: str


def _split_long(paragraph: str) -> list[str]:
    """Break an oversized paragraph at a line, sentence or word boundary."""
    pieces = []
    while len(paragraph) > MAX_CHARS:
        window = paragraph[:MAX_CHARS]
        for separator in ("\n", ". ", " "):
            cut = window.rfind(separator)
            if cut > MAX_CHARS // 2:
                cut += len(separator)
                break
        else:
            cut = MAX_CHARS
        pieces.append(paragraph[:cut].strip())
        paragraph = paragraph[cut:].strip()
    return [*pieces, paragraph]


def chunk(pages: list[Page], markdown: bool = False) -> list[Chunk]:
    heading = MARKDOWN_HEADING if markdown else CONTRACT_HEADING
    chunks: list[Chunk] = []
    section: str | None = None
    buffer: list[str] = []
    lines: list[str] = []
    page_number: int | None = None
    heading_only = False  # a contract heading is waiting for its first body text

    def end_paragraph():
        paragraph = "\n".join(lines).strip()
        lines.clear()
        if not paragraph:
            return
        for piece in _split_long(paragraph):
            if buffer and len("\n\n".join([*buffer, piece])) > MAX_CHARS:
                end_chunk()
            buffer.append(piece)

    def end_chunk():
        if buffer:
            chunks.append(Chunk(section, page_number, "\n\n".join(buffer)))
            buffer.clear()

    # Chunks never cross a page, so every citation has one page number.
    # The section carries over to the next page.
    for page in pages:
        page_number = page.number
        for line in page.text.split("\n"):
            match = heading.match(line)
            if match:
                end_paragraph()
                # "ARTICLE 6" followed by "6.1 Fees" stays with the text below it.
                if not heading_only:
                    end_chunk()
                section = (match.group(1) if markdown else line).strip()
                if not markdown:
                    lines.append(line)  # contract headings often carry meaning
                    heading_only = True
            elif not line.strip():
                end_paragraph()
            else:
                lines.append(line)
                heading_only = False
        end_paragraph()
        end_chunk()

    return chunks
