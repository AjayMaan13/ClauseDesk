"""Load contracts and their expert clause labels from CUAD_v1.json.

CUAD (Contract Understanding Atticus Dataset), The Atticus Project, CC BY 4.0.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from app.ingest.parse import Metadata, Page, ParsedDocument


@dataclass(frozen=True)
class Span:
    start: int  # character offset in the contract text
    text: str


@dataclass(frozen=True)
class Contract:
    document: ParsedDocument
    clauses: dict[str, list[Span]]  # category -> labelled spans, for the evals


def load_contracts(path: Path, limit: int = 20) -> list[Contract]:
    """The first `limit` contracts in file order, so every run picks the same ones."""
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    contracts = []
    for entry in data[:limit]:
        title = entry["title"]
        paragraph = entry["paragraphs"][0]
        document = ParsedDocument(
            source_path=f"cuad/{title}",
            metadata=Metadata(
                title=title,
                doc_type="contract",
                department="legal",
                allowed_roles=["legal", "procurement"],
            ),
            pages=[Page(None, paragraph["context"])],
        )
        clauses = {
            question["id"].rsplit("__", 1)[1]: [
                Span(answer["answer_start"], answer["text"]) for answer in question["answers"]
            ]
            for question in paragraph["qas"]
        }
        contracts.append(Contract(document, clauses))
    return contracts
