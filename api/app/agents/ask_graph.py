"""ReAct as an explicit graph:  agent -> tools -> agent -> ... -> end

The agent node asks the model what to do. The tools node does it. The loop ends
when the model answers without calling a tool, or after MAX_STEPS tool calls,
when it is made to answer with tools switched off.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.tools import DEFINITIONS, Toolbox
from app.guardrails.output import check_answer

MAX_STEPS = 5  # tool calls per question
PROMPT_VERSION = "ask.v1"
SYSTEM_PROMPT = (Path(__file__).parents[1] / "prompts" / f"{PROMPT_VERSION}.md").read_text()


class State(TypedDict):
    messages: list[dict]
    steps: int  # tool calls used
    retrieved: set[int]  # chunk ids the answer may cite
    trace: list[dict]
    answer: str


@dataclass(frozen=True)
class AskResult:
    status: str
    answer: str
    citations: list[int]
    reason: str | None
    trace: list[dict]
    model: str
    prompt_version: str

    @property
    def tool_steps(self) -> list[dict]:
        return [entry for entry in self.trace if entry["type"] == "tool"]


def _milliseconds(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def build_graph(chat, toolbox: Toolbox):
    def agent(state: State) -> dict:
        start = time.perf_counter()
        choice = "auto" if state["steps"] < MAX_STEPS else "none"
        reply = chat.chat(state["messages"], DEFINITIONS, tool_choice=choice)
        entry = {
            "type": "model",
            "ms": _milliseconds(start),
            "prompt_tokens": reply.usage.get("prompt_tokens"),
            "completion_tokens": reply.usage.get("completion_tokens"),
            "cost": reply.usage.get("cost"),
        }
        message = reply.message
        if choice == "none" and reply.tool_calls:  # ignore calls we did not offer
            message = {"role": "assistant", "content": reply.text}
        return {
            "messages": [*state["messages"], message],
            "trace": [*state["trace"], entry],
            "answer": reply.text,
        }

    def tools(state: State) -> dict:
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
                trace.append(
                    {
                        "type": "tool",
                        "tool": name,
                        "arguments": arguments,
                        "ms": _milliseconds(start),
                        "chunk_ids": ids,
                        "error": result.get("error"),
                    }
                )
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


def ask(conn, question: str, role: str, chat, embedder, reranker) -> AskResult:
    graph = build_graph(chat, Toolbox(conn, role, embedder, reranker))
    final = graph.invoke(
        {
            "messages": [
                {"role": "system", "content": f"{SYSTEM_PROMPT}\nThe person asking is signed in with the {role} role."},
                {"role": "user", "content": question},
            ],
            "steps": 0,
            "retrieved": set(),
            "trace": [],
            "answer": "",
        },
        # A backstop only: the step limit above ends the loop well before this.
        {"recursion_limit": 2 * MAX_STEPS + 4},
    )
    verdict = check_answer(final["answer"], final["retrieved"])
    return AskResult(
        verdict.status,
        verdict.answer,
        verdict.citations,
        verdict.reason,
        final["trace"],
        chat.model,
        PROMPT_VERSION,
    )
