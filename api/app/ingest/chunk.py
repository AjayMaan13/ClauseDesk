"""Cut a document into chunks of about 1,500 characters.

Why chunk at all? Search returns chunks, not whole files. A chunk must be small
enough to be about one thing, and big enough to make sense on its own.

Two steps:
  1. read_paragraphs(): walk the text line by line and label every paragraph
     with the heading it sits under and the page it is on.
  2. pack(): put paragraphs into a chunk until the next one would not fit.

A chunk never contains text from two pages (so every citation has one page
number), and a new heading starts a new chunk.
"""

import re
from dataclasses import dataclass

from app.ingest.parse import Page

# Part of the "has this file changed?" hash. Change it whenever the chunking
# rules change, so every file is ingested again with the new rules.
VERSION = "2"
MAX_CHARS = 1500

# Markdown: "## Approval limits" is a heading.
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")

# Contracts have no markup. Headings look like "ARTICLE IV", "12. TERMINATION"
# or "3.2 Payment Terms".
CONTRACT_HEADING = re.compile(
    r"^\s*(?:(?:ARTICLE|SECTION)\s+[0-9IVXL]+\b.{0,80}"
    r"|\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Za-z ,&/'-]{2,60}\.?)\s*$"
)


@dataclass(frozen=True)
class Chunk:
    section: str | None  # the heading it sits under, shown in citations
    page: int | None  # None for files that have no pages
    content: str


@dataclass(frozen=True)
class Paragraph:
    section: str | None
    page: int | None
    text: str
    starts_new_chunk: bool  # a heading or a new page came just before it


# --- Step 1: label every paragraph ------------------------------------------


def read_paragraphs(pages: list[Page], markdown: bool = False) -> list[Paragraph]:
    heading_pattern = MARKDOWN_HEADING if markdown else CONTRACT_HEADING

    paragraphs: list[Paragraph] = []
    section: str | None = None  # the heading we are currently under
    lines: list[str] = []  # lines of the paragraph being read
    break_before_next = False  # the next paragraph must start a new chunk
    last_line_was_heading = False

    def finish_paragraph(page_number):
        """Turn the lines read so far into one Paragraph."""
        nonlocal break_before_next
        text = "\n".join(lines).strip()
        lines.clear()
        if text:
            paragraphs.append(Paragraph(section, page_number, text, break_before_next))
            break_before_next = False

    for page in pages:
        break_before_next = True  # a chunk never crosses a page
        for line in page.text.split("\n"):
            heading = heading_pattern.match(line)

            if heading:
                finish_paragraph(page.number)
                # Two headings in a row ("ARTICLE 6" then "6.1 Fees") stay
                # together; otherwise a heading starts a new chunk.
                if not last_line_was_heading:
                    break_before_next = True
                if markdown:
                    section = heading.group(1).strip()  # heading text is not body text
                else:
                    section = line.strip()
                    lines.append(line)  # contract headings carry meaning, keep them
                    last_line_was_heading = True
            elif not line.strip():
                finish_paragraph(page.number)  # a blank line ends a paragraph
            else:
                lines.append(line)
                last_line_was_heading = False
        finish_paragraph(page.number)

    return paragraphs


# --- Step 2: pack paragraphs into chunks ------------------------------------


def split_long(text: str) -> list[str]:
    """Break a paragraph longer than MAX_CHARS, preferably at a line end,
    then a sentence end, then a space."""
    pieces = []
    while len(text) > MAX_CHARS:
        window = text[:MAX_CHARS]
        for separator in ("\n", ". ", " "):
            cut = window.rfind(separator)
            if cut > MAX_CHARS // 2:  # not so early that the piece is tiny
                cut += len(separator)
                break
        else:
            cut = MAX_CHARS  # no separator at all: cut hard
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*pieces, text]


def pack(paragraphs: list[Paragraph]) -> list[Chunk]:
    chunks: list[Chunk] = []
    waiting: list[Paragraph] = []  # paragraphs for the chunk being built

    def write_chunk(section):
        if waiting:
            content = "\n\n".join(p.text for p in waiting)
            chunks.append(Chunk(section, waiting[0].page, content))
            waiting.clear()

    for paragraph in paragraphs:
        if paragraph.starts_new_chunk:
            write_chunk(waiting[-1].section if waiting else None)

        for piece in split_long(paragraph.text):
            would_be = "\n\n".join([*(p.text for p in waiting), piece])
            if waiting and len(would_be) > MAX_CHARS:
                # The chunk is full. It is labelled with the section of the
                # paragraph that did not fit (kept as it was, so chunks and
                # eval results do not change).
                write_chunk(paragraph.section)
            waiting.append(Paragraph(paragraph.section, paragraph.page, piece, False))

    write_chunk(waiting[-1].section if waiting else None)
    return chunks


def chunk(pages: list[Page], markdown: bool = False) -> list[Chunk]:
    return pack(read_paragraphs(pages, markdown))
