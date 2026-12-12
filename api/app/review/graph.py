"""Contract review: a FIXED sequence of steps, with a pause for a person.

    extract -> retrieve_rules -> compare -> draft -> await_approval -> record
                                                          |
                                              pauses here until a person decides

Why a fixed graph and not an agent that picks its own tools? A compliance review
must do the same steps in the same order every time, so results can be compared
and audited. (Ask is the opposite: open questions need flexible tool use.)

Pausing: `await_approval` calls interrupt(). LangGraph saves the whole state in
Postgres (the "checkpoint") and stops. Hours later, even after the server restarts,
resuming with the same thread id (we use the review id) continues from the saved
state with the person's decision.

IMPORTANT: when a node resumes after interrupt(), the WHOLE node runs again from
its first line. So code before interrupt() must have no side effects. That is why
`await_approval` only reads, and the database writes happen in `draft` (before the
pause) and `record` (after it).
"""

from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.config import settings
from app.retrieval.search import NOT_FOUND_BELOW, search
from app.review import store
from app.review.llm import Usage, ask_for, build_request, read_answer
from app.review.rules import Rule, load_rules
from app.review.schemas import Decision, DraftReport, FindingReport

REVIEW_PROMPT_VERSION = "review.v2"
PROMPTS = Path(__file__).parents[1] / "prompts"
COMPARE_PROMPT = (PROMPTS / "review_compare.v2.md").read_text()
DRAFT_PROMPT = (PROMPTS / "review_draft.v2.md").read_text()

EXCERPTS_PER_RULE = 3  # how many contract chunks the model sees for each rule

COMPARE_TOOL = "report_finding"
COMPARE_TOOL_DESCRIPTION = "Report whether the contract meets the rule."

NO_CHANGES_DRAFT = (
    "Hello,\n\nWe have reviewed the draft agreement against our vendor standards and have no"
    " changes to request at this time.\n\nRegards,\nLarkfield Group Procurement"
)


class ReviewError(Exception):
    """The review cannot continue (for example, the contract has no text)."""


class ReviewState(TypedDict):
    """Everything the graph remembers. Only plain values (dicts, lists, strings,
    numbers) go in here, because it is saved to the database at every step."""

    review_id: int
    document_id: int
    role: str  # the reviewer's role: searches only see what this role may read
    title: str
    clauses: dict  # rule id -> the contract excerpts found for it
    findings: list  # one dict per rule: verdict, flagged, severity, chunk_id, explanation
    draft: str
    decision: dict
    cost: float  # model spend so far, USD
    prompt_tokens: int  # tokens sent to the model so far
    cached_tokens: int  # of those, how many the provider served from its prompt cache


class ReviewAgent:
    """The graph's steps (one method each) and the wiring between them."""

    def __init__(self, conn, chat, embedder, reranker, reports: dict | None = None):
        self.conn = conn
        self.chat = chat
        self.embedder = embedder
        self.reranker = reranker
        self.rules = load_rules()
        # Model answers that are already known, for a review that was sent as a
        # batch: rule id -> FindingReport (or None if it was unreadable).
        # Without an entry for a rule, `compare` asks the model itself.
        self.reports = reports or {}

    # --- step 1: load the contract --------------------------------------------

    def extract(self, state: ReviewState) -> dict:
        row = self.conn.execute(
            "SELECT d.title, count(c.id) FROM documents d LEFT JOIN chunks c ON c.document_id = d.id"
            " WHERE d.id = %s GROUP BY d.id",
            (state["document_id"],),
        ).fetchone()
        if row is None or row[1] == 0:
            raise ReviewError("the contract has no text to review")
        return {"title": row[0]}

    # --- step 2: for each rule, find the relevant clause in THIS contract ----------

    def retrieve_rules(self, state: ReviewState) -> dict:
        if state["clauses"]:
            return {}  # a batch already found them; the model was shown exactly these
        clauses = {}
        for rule in self.rules:
            found = search(
                self.conn,
                rule.query,
                state["role"],
                self.embedder,
                self.reranker,
                top_n=EXCERPTS_PER_RULE,
                document_id=state["document_id"],  # search inside this contract only
            )
            hits = found.hits
            if found.reranked and hits and hits[0].score < NOT_FOUND_BELOW:
                hits = []  # nothing in the contract is about this rule
            clauses[rule.id] = [
                {"chunk_id": h.chunk_id, "section": h.section, "text": h.content} for h in hits
            ]
        return {"clauses": clauses}

    # --- step 3: compare each clause with its rule ----------------------------------

    def compare(self, state: ReviewState) -> dict:
        findings, spent = [], Usage()
        for rule in self.rules:
            finding, used = self.check_rule(rule, state["clauses"][rule.id])
            findings.append(finding)
            spent += used
        return {"findings": findings, **add_usage(state, spent)}

    def check_rule(self, rule: Rule, excerpts: list[dict]) -> tuple[dict, Usage]:
        """Decide one rule. Returns (finding, what the model call cost)."""
        spent = Usage()
        report = None
        if excerpts:
            if rule.id in self.reports:
                report = self.reports[rule.id]  # answered earlier, in a batch
            else:
                report, spent = self.ask_model(rule, excerpts)
        return judge(rule, excerpts, report), spent

    def ask_model(self, rule: Rule, excerpts: list[dict]) -> tuple[FindingReport | None, Usage]:
        return ask_for(
            self.chat,
            COMPARE_PROMPT,
            format_for_model(rule, excerpts),
            COMPARE_TOOL,
            COMPARE_TOOL_DESCRIPTION,
            FindingReport,
        )

    # --- step 4: draft the reply to the vendor, and save the results ---------------

    def draft(self, state: ReviewState) -> dict:
        flagged = [f for f in state["findings"] if f["flagged"]]
        spent = Usage()

        if not flagged:
            draft = NO_CHANGES_DRAFT
        else:
            rules = {rule.id: rule for rule in self.rules}
            problems = "\n".join(
                f"- {rules[f['rule_id']].text} Problem: {f['explanation']}" for f in flagged
            )
            report, spent = ask_for(
                self.chat,
                DRAFT_PROMPT,
                f"Contract: {state['title']}\n\nProblems found:\n{problems}",
                "write_draft",
                "Write the draft reply to the vendor.",
                DraftReport,
            )
            draft = report.draft if report else plain_draft(state["title"], flagged, rules)

        # Saving happens HERE, before the pause, so await_approval has nothing to repeat.
        totals = add_usage(state, spent)
        store.save_results(self.conn, state["review_id"], state["findings"], draft, totals)
        return {"draft": draft, **totals}

    # --- step 5: pause until a person decides ---------------------------------------

    def await_approval(self, state: ReviewState) -> dict:
        # First time through: interrupt() stops the graph and hands this payload to the
        # caller. After a person decides, the node runs again from the top and
        # interrupt() returns their decision instead. No side effects before this line!
        decision = interrupt(
            {
                "review_id": state["review_id"],
                "flagged": [f["rule_id"] for f in state["findings"] if f["flagged"]],
                "draft": state["draft"],
            }
        )
        return {"decision": decision}

    # --- step 6: write down the decision ---------------------------------------------

    def record(self, state: ReviewState) -> dict:
        store.record_decision(self.conn, state["review_id"], Decision.model_validate(state["decision"]))
        return {}

    # --- wiring ------------------------------------------------------------------

    def build_graph(self, checkpointer):
        graph = StateGraph(ReviewState)
        steps = [
            ("extract", self.extract),
            ("retrieve_rules", self.retrieve_rules),
            ("compare", self.compare),
            ("draft", self.draft),
            ("await_approval", self.await_approval),
            ("record", self.record),
        ]
        for name, function in steps:
            graph.add_node(name, function)
        graph.add_edge(START, "extract")
        for (before, _), (after, _) in zip(steps, steps[1:]):
            graph.add_edge(before, after)
        graph.add_edge("record", END)
        return graph.compile(checkpointer=checkpointer)


def add_usage(state: ReviewState, spent: Usage) -> dict:
    """The state's running totals with `spent` added."""
    return {
        "cost": state["cost"] + spent.cost,
        "prompt_tokens": state["prompt_tokens"] + spent.prompt_tokens,
        "cached_tokens": state["cached_tokens"] + spent.cached_tokens,
    }


def judge(rule: Rule, excerpts: list[dict], report: FindingReport | None) -> dict:
    """Turn the model's report on one rule into a finding. Plain code, no model.

    `report` is None when there was nothing to ask (no excerpts) or when the
    model's answer could not be read.
    """
    shown_ids = {e["chunk_id"] for e in excerpts}

    if not excerpts:
        # Nothing to show the model: the answer is "missing", decided by code.
        verdict, chunk_id = "missing", None
        explanation = "No clause about this was found in the contract."
    elif report is None:
        verdict, chunk_id = "unclear", None
        explanation = "The model's answer could not be read. Check this rule by hand."
    elif report.verdict in ("ok", "violation") and report.chunk_id not in shown_ids:
        # A finding must point at a clause that really exists in this contract.
        verdict, chunk_id = "unclear", None
        explanation = "The model did not point to a real clause. Check this rule by hand."
    else:
        verdict, explanation = report.verdict, report.explanation
        chunk_id = report.chunk_id if report.chunk_id in shown_ids else None

    # Does a person need to look at it? Decided by code, not by the model.
    flagged = verdict in ("violation", "unclear") or (
        verdict == "missing" and rule.if_missing == "flag"
    )
    return {
        "rule_id": rule.id,
        "verdict": verdict,
        "flagged": flagged,
        "severity": rule.severity,
        "chunk_id": chunk_id,
        "explanation": explanation,
    }


def compare_request(rule: Rule, excerpts: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """The model request for one rule: (messages, tools, tool_choice). Also used by batches."""
    return build_request(
        COMPARE_PROMPT,
        format_for_model(rule, excerpts),
        COMPARE_TOOL,
        COMPARE_TOOL_DESCRIPTION,
        FindingReport,
    )


def read_finding(tool_calls: list[dict]) -> FindingReport | None:
    """The checked answer inside a model reply, or None if it cannot be read."""
    return read_answer(tool_calls, COMPARE_TOOL, FindingReport)


def format_for_model(rule: Rule, excerpts: list[dict]) -> str:
    """What the model sees for one rule: the rule, then the numbered excerpts."""
    parts = [f"RULE {rule.id}: {rule.text}", "", "Excerpts from the contract:"]
    for e in excerpts:
        heading = f" (section: {e['section']})" if e["section"] else ""
        parts.append(f"\n[c:{e['chunk_id']}]{heading}\n{e['text']}")
    return "\n".join(parts)


def plain_draft(title: str, flagged: list[dict], rules: dict) -> str:
    """Used only if the model could not write a draft: a plain list, written by code."""
    lines = "\n".join(f"- {rules[f['rule_id']].text}" for f in flagged)
    return (
        f"Hello,\n\nWe reviewed the draft agreement ({title}) and need the following to be"
        f" addressed:\n{lines}\n\nRegards,\nLarkfield Group Procurement"
    )


# --- the checkpointer (the database tables that hold paused reviews) ---------------


def setup_checkpointer() -> None:
    """Create LangGraph's tables. Safe to run on every start."""
    with PostgresSaver.from_conn_string(settings.database_url) as saver:
        saver.setup()


@contextmanager
def open_graph(agent: ReviewAgent):
    """A compiled graph connected to the checkpoint tables, for one run or resume."""
    with PostgresSaver.from_conn_string(settings.database_url) as saver:
        yield agent.build_graph(saver)
