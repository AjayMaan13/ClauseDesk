"""The Ask agent: a ReAct loop built as a LangGraph graph.

ReAct = Reason + Act. The model reasons about what it needs, acts by calling a
tool (search, read a section, check a threshold), reads the result, and repeats
until it can answer:

        START -> [call_model] --tool calls?--> [run_tools] --+
                     ^   |                                   |
                     |   +--no tool calls--> END             |
                     +--------------------------------------+

Two limits stop it running away: after MAX_STEPS tool calls, or once MAX_COST_USD
is spent, the tools are switched off and the model must answer with what it has.

While it runs, the nodes send events to the browser:
  "step"   a tool was used          "token"  a piece of answer text
  "reset"  the text so far was not the answer (the model went on to call a tool)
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
from app.cache import answers
from app.guardrails.input import BLOCKED_MESSAGE, screen_question
from app.guardrails.output import NOT_FOUND, check_answer
from app.openrouter import cached_tokens

MAX_STEPS = 5  # tool calls per question
MAX_COST_USD = 0.02  # chat spend per question; a normal one is well under 0.001
PROMPT_VERSION = "ask.v2"
SYSTEM_PROMPT = (Path(__file__).parents[1] / "prompts" / f"{PROMPT_VERSION}.md").read_text()


class State(TypedDict):
    """Everything the graph remembers between nodes."""

    messages: list[dict]  # the whole conversation with the model, tool results included
    steps: int  # tool calls used so far
    cost: float  # chat spend so far, in USD
    retrieved: set[int]  # chunk ids the answer is allowed to cite
    trace: list[dict]  # a record of every model call and tool call, for debugging
    answer: str  # the model's latest text


@dataclass(frozen=True)
class AskResult:
    status: str  # "answered", "not_found", "rejected" or "blocked"
    answer: str
    citations: list[int]
    reason: str | None
    trace: list[dict]
    model: str
    prompt_version: str
    redacted: list[str] = field(default_factory=list)  # kinds of personal data removed
    cached: bool = False  # True if this exact question was answered before and reused

    @property
    def tool_steps(self) -> list[dict]:
        return [entry for entry in self.trace if entry["type"] == "tool"]


def milliseconds_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def make_emitter():
    """A function that sends an event to whoever is listening to the graph.
    Must be called from inside a graph node."""
    writer = get_stream_writer()

    def emit(event: str, data: dict) -> None:
        writer({"event": event, "data": data})

    return emit


class TextRelay:
    """Passes streamed text on to the browser, except text that might be the
    start of the NOT_FOUND marker.

    If the model is going to say NOT_FOUND, the browser should never show that
    word. So while the text so far could still become "NOT_FOUND" (for example
    "NOT_" or "NOT_FOU") we hold it back. The first piece that rules it out,
    such as "Yes", releases everything held, and from then on text goes straight through.
    """

    def __init__(self, emit):
        self._emit = emit
        self.held = ""  # text received but not yet sent
        self.shown = False  # has any text been sent?

    def __call__(self, piece: str) -> None:
        if self.shown:
            self._emit("token", {"text": piece})
            return
        self.held += piece
        so_far = self.held.lstrip()
        could_be_not_found = NOT_FOUND.startswith(so_far) or so_far.startswith(NOT_FOUND)
        if not could_be_not_found:
            self.flush()

    def flush(self) -> None:
        """Send whatever is being held."""
        if self.held:
            self._emit("token", {"text": self.held})
            self.shown, self.held = True, ""


class AskAgent:
    """The two graph nodes and the choice between them. Holds the model and the tools."""

    def __init__(self, chat, toolbox: Toolbox):
        self.chat = chat
        self.toolbox = toolbox

    # --- node 1: ask the model what to do ------------------------------------

    def call_model(self, state: State) -> dict:
        emit = make_emitter()
        start = time.perf_counter()

        # Once a limit is hit, tell the model it may not use tools any more.
        within_limits = state["steps"] < MAX_STEPS and state["cost"] < MAX_COST_USD
        tool_choice = "auto" if within_limits else "none"

        relay = TextRelay(emit)
        reply = self.chat.stream(state["messages"], DEFINITIONS, tool_choice, relay)

        message = reply.message
        if tool_choice == "none" and reply.tool_calls:
            # The model tried to use a tool we did not offer. Ignore the call.
            message = {"role": "assistant", "content": reply.text}

        if message.get("tool_calls"):
            # The model is calling a tool, so any text it streamed ("Let me
            # check...") was not the answer. Tell the browser to drop it.
            if relay.shown:
                emit("reset", {})
        elif not relay.held.lstrip().startswith(NOT_FOUND):
            relay.flush()  # a short answer may still be held; send it now

        cost = reply.usage.get("cost") or 0.0
        trace_entry = {
            "type": "model",
            "ms": milliseconds_since(start),
            "prompt_tokens": reply.usage.get("prompt_tokens"),
            "cached_tokens": cached_tokens(reply.usage),  # served from the provider's prompt cache
            "completion_tokens": reply.usage.get("completion_tokens"),
            "cost": cost,
        }
        return {
            "messages": [*state["messages"], message],
            "trace": [*state["trace"], trace_entry],
            "cost": state["cost"] + cost,
            "answer": reply.text,
        }

    # --- node 2: do what the model asked -------------------------------------

    def run_one_tool(self, call: dict) -> tuple[dict, list[int], dict]:
        """Run one tool call. Returns (result for the model, chunk ids it may now
        cite, trace entry)."""
        name = call["function"]["name"]
        start = time.perf_counter()
        arguments: dict = {}
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            result, ids = {"error": "arguments were not valid JSON"}, []
        else:
            result, ids = self.toolbox.run(name, arguments)

        trace_entry = {
            "type": "tool",
            "tool": name,
            "arguments": arguments,
            "ms": milliseconds_since(start),
            "chunk_ids": ids,
            "error": result.get("error"),
        }
        return result, ids, trace_entry

    def run_tools(self, state: State) -> dict:
        emit = make_emitter()
        messages = list(state["messages"])
        trace = list(state["trace"])
        retrieved = set(state["retrieved"])
        steps = state["steps"]

        # The model may ask for several tools at once. Every call must get a
        # reply, even one over the limit, or the next model call is rejected.
        for call in state["messages"][-1]["tool_calls"]:
            if steps >= MAX_STEPS:
                result, ids = {"error": "step limit reached, answer with what you have"}, []
            else:
                steps += 1
                result, ids, trace_entry = self.run_one_tool(call)
                trace.append(trace_entry)
                emit("step", {k: v for k, v in trace_entry.items() if k != "type"})

            retrieved.update(ids)  # these chunks may now be cited
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
        return {"messages": messages, "trace": trace, "retrieved": retrieved, "steps": steps}

    # --- the edge: what comes after the model? -------------------------------

    @staticmethod
    def after_model(state: State) -> str:
        wants_tools = state["messages"][-1].get("tool_calls")
        return "run_tools" if wants_tools else END

    def build_graph(self):
        graph = StateGraph(State)
        graph.add_node("call_model", self.call_model)
        graph.add_node("run_tools", self.run_tools)
        graph.add_edge(START, "call_model")
        graph.add_conditional_edges("call_model", self.after_model, ["run_tools", END])
        graph.add_edge("run_tools", "call_model")
        return graph.compile()


def start_state(question: str, role: str) -> State:
    system_message = f"{SYSTEM_PROMPT}\nThe person asking is signed in with the {role} role."
    return {
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": question},
        ],
        "steps": 0,
        "cost": 0.0,
        "retrieved": set(),
        "trace": [],
        "answer": "",
    }


def ask_events(conn, question: str, role: str, chat, embedder, reranker) -> Iterator[tuple]:
    """Yield ("step" | "token" | "reset", data) as they happen, then ("result", AskResult).

    The order of events:
      1. Screen the question (input guardrail). A blocked question stops here.
      2. Look for the same question in the answer cache. A hit stops here too.
      3. Run the agent graph, passing its events on.
      4. Check the finished answer (output guardrail), cache it if it is verified,
         and yield the result.

    Closing the generator stops the agent before its next model call, which is
    how a browser that disconnects stops the spending.
    """
    screening = screen_question(question)
    if screening.blocked:
        yield "result", AskResult(
            status="blocked",
            answer=BLOCKED_MESSAGE,
            citations=[],
            reason=screening.blocked,
            trace=[],
            model=chat.model,
            prompt_version=PROMPT_VERSION,
            redacted=screening.redacted,
        )
        return

    # The cache is keyed on the redacted question, so personal data is never stored.
    cache_key = answers.make_key(conn, screening.question, role, PROMPT_VERSION, chat.model)
    if hit := answers.lookup(conn, cache_key):
        yield "token", {"text": hit.answer}
        yield "result", AskResult(
            status="answered",
            answer=hit.answer,
            citations=hit.citations,
            reason=None,
            trace=[],
            model=chat.model,
            prompt_version=PROMPT_VERSION,
            redacted=screening.redacted,
            cached=True,
        )
        return

    # From here on the agent only ever sees the redacted question.
    agent = AskAgent(chat, Toolbox(conn, role, embedder, reranker))
    initial = start_state(screening.question, role)

    final = initial
    for part in agent.build_graph().stream(
        initial,
        # A backstop only: MAX_STEPS ends the loop well before this.
        {"recursion_limit": 2 * MAX_STEPS + 4},
        stream_mode=["custom", "values"],  # custom = our events, values = the state
        version="v2",
    ):
        if part["type"] == "custom":
            yield part["data"]["event"], part["data"]["data"]
        else:
            final = part["data"]  # the last one is the finished state

    verdict = check_answer(final["answer"], final["retrieved"])
    if verdict.status == "answered":  # only answers that passed every check are remembered
        answers.store(conn, cache_key, verdict.answer, verdict.citations)
    yield "result", AskResult(
        status=verdict.status,
        answer=verdict.answer,
        citations=verdict.citations,
        reason=verdict.reason,
        trace=final["trace"],
        model=chat.model,
        prompt_version=PROMPT_VERSION,
        redacted=screening.redacted,
    )


def ask(conn, question: str, role: str, chat, embedder, reranker) -> AskResult:
    """The same agent, for callers that only want the end result."""
    for name, data in ask_events(conn, question, role, chat, embedder, reranker):
        if name == "result":
            return data
