"""Ask the model a question and get back a checked, structured answer.

A free-text reply is hard to use in code ("Yes, probably a violation, I think?").
So we hand the model ONE tool and force it to call that tool. The tool's
arguments are the answer, in a shape we define with Pydantic:

    ask_for(chat, system, user, "report_finding", "...", FindingReport)
        -> FindingReport(verdict="violation", chunk_id=12, explanation="...")

The same request can also be sent in a batch (see app/batch): build_request()
makes it, and read_answer() checks whatever comes back, however it was sent.
"""

from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from app.agents.tools import tool_definition
from app.openrouter import cached_tokens

ATTEMPTS = 2  # one retry if the model's answer is not in the right shape


@dataclass(frozen=True)
class Usage:
    """What model calls cost: dollars and tokens. Adding two of them adds each part."""

    cost: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens the provider served from its prompt cache

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.cost + other.cost,
            self.prompt_tokens + other.prompt_tokens,
            self.cached_tokens + other.cached_tokens,
        )

    @staticmethod
    def of(usage: dict) -> "Usage":
        """From the `usage` part of a model response."""
        return Usage(
            usage.get("cost") or 0.0, usage.get("prompt_tokens") or 0, cached_tokens(usage)
        )


def build_request(
    system: str, user: str, tool_name: str, description: str, schema: type[BaseModel]
) -> tuple[list[dict], list[dict], dict]:
    """Returns (messages, tools, tool_choice) that make the model answer through the tool."""
    tool = tool_definition(tool_name, description, schema)
    force_this_tool = {"type": "function", "function": {"name": tool_name}}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return messages, [tool], force_this_tool


def read_answer(tool_calls: list[dict], tool_name: str, schema: type[BaseModel]) -> BaseModel | None:
    """The first call to our tool whose arguments have the right shape, else None."""
    for call in tool_calls:
        if call["function"]["name"] != tool_name:
            continue
        try:
            return schema.model_validate_json(call["function"]["arguments"] or "{}")
        except ValidationError:
            pass  # wrong shape: not usable
    return None


def ask_for(
    chat, system: str, user: str, tool_name: str, description: str, schema: type[BaseModel]
) -> tuple[BaseModel | None, Usage]:
    """Returns (the checked answer, or None if the model never got it right; what it cost)."""
    messages, tools, tool_choice = build_request(system, user, tool_name, description, schema)

    spent = Usage()
    for _ in range(ATTEMPTS):
        reply = chat.chat(messages, tools, tool_choice)
        spent += Usage.of(reply.usage)
        if answer := read_answer(reply.tool_calls, tool_name, schema):
            return answer, spent
    return None, spent
