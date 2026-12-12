"""Check an answer before it is trusted (the output guardrail). Code decides, not the model.

The model must put a citation like [c:12] after every fact, where 12 is the id
of a chunk that one of its tools returned. check_answer() then enforces:
  * "NOT_FOUND" means the documents do not answer the question: say exactly that;
  * every cited id must be a chunk really retrieved during this question
    (a model that invents "[c:999]" is rejected);
  * an answer with no citation at all is rejected.

What this proves: the cited chunks exist and were retrieved for this role.
What it does NOT prove: that every sentence is really supported by them.
"""

import re
from dataclasses import dataclass

NOT_FOUND = "NOT_FOUND"
NOT_FOUND_MESSAGE = "I could not find that in the documents you have access to."
REJECTED_MESSAGE = "I could not produce an answer backed by the documents."

# A citation is a bracket holding one or more "c:<number>": [c:1] or [c:1, c:2].
_BRACKET = re.compile(r"\[[^\[\]]*c:\s*\d+[^\[\]]*\]")
_ID = re.compile(r"c:\s*(\d+)")


@dataclass(frozen=True)
class Verdict:
    """The outcome of checking an answer."""

    status: str  # "answered", "not_found" or "rejected"
    answer: str  # what to show the user
    citations: list[int]
    reason: str | None = None  # why it was rejected, for logs


def cited_ids(text: str) -> list[int]:
    """Ids from [c:1], [c:1][c:2] or [c:1, c:2], in order of first use."""
    ids = [int(i) for bracket in _BRACKET.findall(text) for i in _ID.findall(bracket)]
    return list(dict.fromkeys(ids))  # drops repeats, keeps order


def check_answer(text: str, retrieved: set[int]) -> Verdict:
    """`retrieved` is the set of chunk ids the tools returned for this question."""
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
