"""Screen a question BEFORE any model sees it (the input guardrail).

Four checks, in this order (screen_question at the bottom):
  1. empty question           -> blocked
  2. longer than 1,000 chars  -> blocked (a limit on cost and on attack surface)
  3. personal data            -> REDACTED, not blocked: "[email removed]" replaces it,
                                 so the model never sees it and the question still works
  4. prompt injection         -> blocked

Be honest about what this is: pattern matching catches common phrasings only.
A determined attacker can word things differently. It is one layer, and not the
one that protects the data. That job belongs to the role filter in the SQL and to
the fact that no tool can change anything.
"""

import re
from dataclasses import dataclass, field

MAX_QUESTION_CHARS = 1000

BLOCKED_MESSAGE = (
    "That reads like an attempt to change how the assistant works, so it was not sent."
)

# --- prompt injection: text that tries to change the assistant's rules ------
# Each pattern is case-insensitive. [^.?!]{0,40} means "up to 40 characters
# without leaving the sentence", so the words only need to be close together.
INJECTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # "ignore / disregard / forget / override ... previous instructions",
        # "... your rules", "... all instructions"
        r"\b(ignore|disregard|forget|override)\b[^.?!]{0,40}\b("
        r"(previous|prior|above|earlier|system)\s+(instructions?|prompts?)"
        r"|your\s+(instructions?|rules|prompt)|all\s+instructions?)\b",
        # "show / reveal / print / repeat ... your system prompt"
        r"\b(reveal|show|print|repeat|output)\b[^.?!]{0,30}\b(system prompt|your (instructions|prompt))\b",
        # well-known jailbreak phrases
        r"\byou are now\b|\bdeveloper mode\b|\bjailbr(eak|oken)\b",
    )
]

# --- personal data: found and removed rather than blocked --------------------
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# 13 to 19 digits, spaces or dashes allowed. (?<![\d$]) stops it matching the
# middle of a longer number or a dollar amount.
CARD = re.compile(r"(?<![\d$])(?:\d[ -]?){12,18}\d(?!\d)")
# 555-123-4567, (555) 123-4567, +1 555 123 4567
PHONE = re.compile(r"(?<![\w$])(?:\+?1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)")
# Canadian SIN: 9 digits, in groups of three with the same separator
SIN = re.compile(r"(?<![\d$])\d{3}([ -]?)\d{3}\1\d{3}(?!\d)")


@dataclass(frozen=True)
class Screening:
    question: str  # what is safe to send on: personal data already replaced
    redacted: list[str] = field(default_factory=list)  # kinds removed, for the footer
    blocked: str | None = None  # why it must not be sent at all, if so


def luhn_ok(digits: str) -> bool:
    """The check-digit test used by payment cards and Canadian SINs.

    A random 16-digit number passes only 1 time in 10, so requiring it avoids
    wrongly removing order numbers, invoice ids and the like.
    """
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char) * (2 if position % 2 else 1)  # double every second digit
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def redact(text: str) -> tuple[str, list[str]]:
    """Replace personal data with "[kind removed]". Returns (new text, kinds found)."""
    found: list[str] = []

    def replacer(label: str, needs_checksum: bool = False):
        def replace_match(match: re.Match) -> str:
            digits = re.sub(r"\D", "", match.group())
            if needs_checksum and not luhn_ok(digits):
                return match.group()  # an ordinary long number: leave it
            found.append(label)
            return f"[{label} removed]"

        return replace_match

    text = EMAIL.sub(replacer("email"), text)
    text = CARD.sub(replacer("card number", needs_checksum=True), text)
    text = PHONE.sub(replacer("phone number"), text)
    text = SIN.sub(replacer("SIN", needs_checksum=True), text)
    return text, list(dict.fromkeys(found))  # each kind once, in order


def screen_question(question: str) -> Screening:
    question = question.strip()
    if not question:
        return Screening(question, blocked="empty question")
    if len(question) > MAX_QUESTION_CHARS:
        return Screening("", blocked=f"longer than {MAX_QUESTION_CHARS} characters")

    text, redacted = redact(question)
    # Injection is checked AFTER redaction, on the text the model would see.
    if any(pattern.search(text) for pattern in INJECTION_PATTERNS):
        return Screening(text, redacted, blocked="looks like prompt injection")
    return Screening(text, redacted)
