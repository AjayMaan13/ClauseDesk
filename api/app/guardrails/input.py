"""Screen a question before any model sees it.

Pattern matching catches common cases only. It can be bypassed, and it is not
what protects the data: the role filter and the lack of any acting tool do that.
"""

import re
from dataclasses import dataclass, field

MAX_QUESTION_CHARS = 1000

BLOCKED_MESSAGE = (
    "That reads like an attempt to change how the assistant works, so it was not sent."
)

_INJECTION = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(ignore|disregard|forget|override)\b[^.?!]{0,40}\b("
        r"(previous|prior|above|earlier|system)\s+(instructions?|prompts?)"
        r"|your\s+(instructions?|rules|prompt)|all\s+instructions?)\b",
        r"\b(reveal|show|print|repeat|output)\b[^.?!]{0,30}\b(system prompt|your (instructions|prompt))\b",
        r"\byou are now\b|\bdeveloper mode\b|\bjailbr(eak|oken)\b",
    )
]

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD = re.compile(r"(?<![\d$])(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE = re.compile(r"(?<![\w$])(?:\+?1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)")
_SIN = re.compile(r"(?<![\d$])\d{3}([ -]?)\d{3}\1\d{3}(?!\d)")


@dataclass(frozen=True)
class Screening:
    question: str  # with personal data replaced
    redacted: list[str] = field(default_factory=list)
    blocked: str | None = None  # why, if it must not be sent


def _luhn(digits: str) -> bool:
    """The check digit used by payment cards and Canadian SINs."""
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char) * (2 if position % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def replace(label: str, needs_checksum: bool = False):
        def substitute(match: re.Match) -> str:
            if needs_checksum and not _luhn(re.sub(r"\D", "", match.group())):
                return match.group()  # an ordinary long number
            found.append(label)
            return f"[{label} removed]"

        return substitute

    text = _EMAIL.sub(replace("email"), text)
    text = _CARD.sub(replace("card number", needs_checksum=True), text)
    text = _PHONE.sub(replace("phone number"), text)
    text = _SIN.sub(replace("SIN", needs_checksum=True), text)
    return text, list(dict.fromkeys(found))


def screen_question(question: str) -> Screening:
    question = question.strip()
    if not question:
        return Screening(question, blocked="empty question")
    if len(question) > MAX_QUESTION_CHARS:
        return Screening("", blocked=f"longer than {MAX_QUESTION_CHARS} characters")
    text, redacted = redact(question)
    if any(pattern.search(text) for pattern in _INJECTION):
        return Screening(text, redacted, blocked="looks like prompt injection")
    return Screening(text, redacted)
