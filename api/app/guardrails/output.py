"""Check an answer before it is trusted. Code decides, not the model."""

import re
from dataclasses import dataclass

NOT_FOUND = "NOT_FOUND"
NOT_FOUND_MESSAGE = "I could not find that in the documents you have access to."
REJECTED_MESSAGE = "I could not produce an answer backed by the documents."

_BRACKET = re.compile(r"\[[^\[\]]*c:\s*\d+[^\[\]]*\]")
_ID = re.compile(r"c:\s*(\d+)")


@dataclass(frozen=True)
class Verdict:
    status: str  # "answered", "not_found" or "rejected"
    answer: str
    citations: list[int]
    reason: str | None = None


def cited_ids(text: str) -> list[int]:
    """Ids from [c:1], [c:1][c:2] or [c:1, c:2], in order of first use."""
    ids = [int(i) for bracket in _BRACKET.findall(text) for i in _ID.findall(bracket)]
    return list(dict.fromkeys(ids))


def check_answer(text: str, retrieved: set[int]) -> Verdict:
    text = text.strip()
    # Whatever follows NOT_FOUND is unverified, so it is dropped.
    if text.startswith(NOT_FOUND):
        return Verdict("not_found", NOT_FOUND_MESSAGE, [])
    citations = cited_ids(text)
    invented = [i for i in citations if i not in retrieved]
    if invented:
        return Verdict("rejected", REJECTED_MESSAGE, [], f"cited ids never retrieved: {invented}")
    if not citations:
        return Verdict("rejected", REJECTED_MESSAGE, [], "no citation")
    return Verdict("answered", text, citations)
