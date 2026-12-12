"""Ask the model a question and get back a checked, structured answer.

A free-text reply is hard to use in code ("Yes, probably a violation, I think?").
So we hand the model ONE tool and force it to call that tool. The tool's
arguments are the answer, in a shape we define with Pydantic:

    ask_for(chat, system, user, "report_finding", "...", FindingReport)
        -> FindingReport(verdict="violation", chunk_id=12, explanation="...")
"""

from pydantic import BaseModel, ValidationError

from app.agents.tools import tool_definition

ATTEMPTS = 2  # one retry if the model's answer is not in the right shape


def ask_for(
    chat, system: str, user: str, tool_name: str, description: str, schema: type[BaseModel]
) -> tuple[BaseModel | None, float]:
    """Returns (the checked answer, or None if the model never got it right; cost in USD)."""
    tool = tool_definition(tool_name, description, schema)
    force_this_tool = {"type": "function", "function": {"name": tool_name}}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    cost = 0.0
    for _ in range(ATTEMPTS):
        reply = chat.chat(messages, [tool], force_this_tool)
        cost += reply.usage.get("cost") or 0.0
        for call in reply.tool_calls:
            if call["function"]["name"] != tool_name:
                continue
            try:
                return schema.model_validate_json(call["function"]["arguments"] or "{}"), cost
            except ValidationError:
                pass  # wrong shape: try again
    return None, cost
