"""ReAct as an explicit graph:  agent -> tools -> agent -> ... -> end

The agent node asks the model what to do. The tools node does it. The loop ends
when the model answers without calling a tool. After MAX_STEPS tool calls, or
once MAX_COST_USD is spent, tools are switched off and it must answer.

While it runs, the nodes emit "step", "token" and "reset" events.
"""

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.agents.tools import DEFINITIONS, Toolbox
from app.guardrails.input import BLOCKED_MESSAGE, screen_question
from app.guardrails.output import NOT_FOUND, check_answer

MAX_STEPS = 5  # tool calls per question
MAX_COST_USD = 0.02  # chat spend per question; a normal one is well under 0.001
PROMPT_VERSION = "ask.v2"
SYSTEM_PROMPT = (Path(__file__).parents[1] / "prompts" / f"{PROMPT_VERSION}.md").read_text()


class State(TypedDict):
    messages: list[dict]
    steps: int  # tool calls used
    cost: float
    retrieved: set[int]  # chunk ids the answer may cite
    trace: list[dict]
    answer: str


@dataclass(frozen=True)
class AskResult:
    status: str  # "answered", "not_found", "rejected" or "blocked"
    answer: str
    citations: list[int]
    reason: str | None
    trace: list[dict]
    model: str
    prompt_version: str
    redacted: list[str] = field(default_factory=list)

    @property
    def tool_steps(self) -> list[dict]:
        return [entry for entry in self.trace if entry["type"] == "tool"]


def _milliseconds(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


class _TextRelay:
    """Forward text as it arrives, holding back what may be the NOT_FOUND marker."""

    def __init__(self, emit):
        self._emit = emit
        self.held = ""
        self.shown = False

    def __call__(self, piece: str) -> None:
        if self.shown:
            self._emit("token", {"text": piece})
            return
        self.held += piece
        start = self.held.lstrip()
        if NOT_FOUND.startswith(start) or start.startswith(NOT_FOUND):
            return
        self.flush()

    def flush(self) -> None:
        if self.held:
            self._emit("token", {"text": self.held})
            self.shown, self.held = True, ""


def build_graph(chat, toolbox: Toolbox):
    def agent(state: State) -> dict:
        writer = get_stream_writer()

        def emit(event: str, data: dict) -> None:
            writer({"event": event, "data": data})

        start = time.perf_counter()
        within_limits = state["steps"] < MAX_STEPS and state["cost"] < MAX_COST_USD
        choice = "auto" if within_limits else "none"
        relay = _TextRelay(emit)
        reply = chat.stream(state["messages"], DEFINITIONS, choice, relay)

        message = reply.message
        if choice == "none" and reply.tool_calls:  # ignore calls we did not offer
            message = {"role": "assistant", "content": reply.text}
        if message.get("tool_calls"):
            if relay.shown:  # "Let me check..." was not the answer
                emit("reset", {})
        elif not relay.held.lstrip().startswith(NOT_FOUND):
            relay.flush()

        cost = reply.usage.get("cost") or 0.0
        entry = {
            "type": "model",
            "ms": _milliseconds(start),
            "prompt_tokens": reply.usage.get("prompt_tokens"),
            "completion_tokens": reply.usage.get("completion_tokens"),
            "cost": cost,
        }
        return {
            "messages": [*state["messages"], message],
            "trace": [*state["trace"], entry],
            "cost": state["cost"] + cost,
            "answer": reply.text,
        }

    def tools(state: State) -> dict:
        writer = get_stream_writer()
        messages = list(state["messages"])
        trace = list(state["trace"])
        retrieved = set(state["retrieved"])
        steps = state["steps"]
        # Every call needs a reply, including those over the limit.
        for call in state["messages"][-1]["tool_calls"]:
            name = call["function"]["name"]
            start = time.perf_counter()
            arguments, ids = {}, []
            if steps >= MAX_STEPS:
                result = {"error": "step limit reached, answer with what you have"}
            else:
                steps += 1
                try:
                    arguments = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    result = {"error": "arguments were not valid JSON"}
                else:
                    result, ids = toolbox.run(name, arguments)
                entry = {
                    "type": "tool",
                    "tool": name,
                    "arguments": arguments,
                    "ms": _milliseconds(start),
                    "chunk_ids": ids,
                    "error": result.get("error"),
                }
                trace.append(entry)
                writer({"event": "step", "data": {k: v for k, v in entry.items() if k != "type"}})
            retrieved.update(ids)
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
        return {"messages": messages, "trace": trace, "retrieved": retrieved, "steps": steps}

    def next_node(state: State) -> str:
        return "tools" if state["messages"][-1].get("tool_calls") else END

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", next_node, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile()


def ask_events(conn, question: str, role: str, chat, embedder, reranker) -> Iterator[tuple]:
    """Yield ("step" | "token" | "reset", data) as they happen, then ("result", AskResult).

    Closing the generator stops the agent before its next model call.
    """
    screening = screen_question(question)
    if screening.blocked:
        yield "result", AskResult(
            "blocked",
            BLOCKED_MESSAGE,
            [],
            screening.blocked,
            [],
            chat.model,
            PROMPT_VERSION,
            screening.redacted,
        )
        return

    graph = build_graph(chat, Toolbox(conn, role, embedder, reranker))
    initial = {
        "messages": [
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}\nThe person asking is signed in with the {role} role.",
            },
            {"role": "user", "content": screening.question},
        ],
        "steps": 0,
        "cost": 0.0,
        "retrieved": set(),
        "trace": [],
        "answer": "",
    }
    final = initial
    for part in graph.stream(
        initial,
        # A backstop only: the step limit above ends the loop well before this.
        {"recursion_limit": 2 * MAX_STEPS + 4},
        stream_mode=["custom", "values"],
        version="v2",
    ):
        if part["type"] == "custom":
            yield part["data"]["event"], part["data"]["data"]
        else:
            final = part["data"]

    verdict = check_answer(final["answer"], final["retrieved"])
    yield "result", AskResult(
        verdict.status,
        verdict.answer,
        verdict.citations,
        verdict.reason,
        final["trace"],
        chat.model,
        PROMPT_VERSION,
        screening.redacted,
    )


def ask(conn, question: str, role: str, chat, embedder, reranker) -> AskResult:
    """The same agent, for callers that only want the end result."""
    for name, data in ask_events(conn, question, role, chat, embedder, reranker):
        if name == "result":
            return data
