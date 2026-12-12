"""The three things the Ask agent can do.

  search_documents          find relevant text (hybrid search + rerank)
  get_section               read a whole section when a result looks cut off
  check_approval_threshold  who must approve a purchase of this size

Three rules that matter for safety:
  * The user's role is fixed when the Toolbox is built. The model never supplies
    it, so it cannot ask for another role's documents.
  * The approval rule is plain code, not the model's opinion. Models are bad at
    "is 25,000 above or below the limit?", and a wrong approver is a wrong answer.
  * No tool can change anything. They only read.
"""

from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.retrieval.hybrid import get_chunk
from app.retrieval.search import NOT_FOUND_BELOW, search

SECTION_LIMIT = 6000  # characters

# Mirrors "Approval thresholds" in data/policies/purchasing-approval-policy.md.
# A test fails if the two drift apart.
THRESHOLDS = [  # (upper limit in CAD, approver, requirements)
    (Decimal("5000"), "Manager", []),
    (Decimal("25000"), "Director", []),
    (Decimal("100000"), "Vice President", ["Three written quotes"]),
    (None, "Chief Financial Officer", ["Three written quotes", "Formal request for proposal"]),
]


def approval_for(amount_cad) -> dict:
    """Who approves a purchase of this total value? Decimal avoids float rounding."""
    try:
        amount = Decimal(str(amount_cad))
    except InvalidOperation:
        raise ValueError("amount must be a number") from None
    if not amount.is_finite() or amount <= 0:
        raise ValueError("amount must be a positive number")
    for limit, approver, requirements in THRESHOLDS:
        if limit is None or amount <= limit:
            return {"approver": approver, "requirements": requirements}


# What the model must send for each tool. Anything else is rejected with a
# message the model can read and correct (see Toolbox.run).
class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    source: Literal["policies", "contracts"]


class SectionArgs(BaseModel):
    chunk_id: int = Field(ge=1, le=2**63 - 1)


class ThresholdArgs(BaseModel):
    amount_cad: float = Field(gt=0, allow_inf_nan=False)


def tool_definition(name: str, description: str, args: type[BaseModel]) -> dict:
    """Describe a tool to the model in the format the API expects."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args.model_json_schema(),
        },
    }


DEFINITIONS = [  # sent to the model on every call
    tool_definition(
        "search_documents",
        "Search company documents. source is 'policies' for company rules or"
        " 'contracts' for the text of particular agreements.",
        SearchArgs,
    ),
    tool_definition("get_section", "Read the whole section around a search result.", SectionArgs),
    tool_definition(
        "check_approval_threshold",
        "Who must approve a purchase of this total value in CAD, and what else is required.",
        ThresholdArgs,
    ),
]


class Toolbox:
    def __init__(self, conn, role: str, embedder, reranker):
        self._conn = conn
        self._role = role
        self._embedder = embedder
        self._reranker = reranker
        # tool name -> (what its arguments must look like, the method that does it)
        self._tools = {
            "search_documents": (SearchArgs, self._search),
            "get_section": (SectionArgs, self._section),
            "check_approval_threshold": (ThresholdArgs, self._threshold),
        }

    def run(self, name: str, arguments: dict) -> tuple[dict, list[int]]:
        """Run a tool the model asked for.

        Returns (result to show the model, chunk ids the answer may now cite).
        Mistakes by the model come back as {"error": ...} for it to read, not as
        exceptions, so it can correct itself.
        """
        if name not in self._tools:
            return {"error": f"there is no tool called {name}"}, []
        schema, function = self._tools[name]
        try:
            args = schema.model_validate(arguments)
        except ValidationError as error:
            problems = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors() if e["loc"])
            return {"error": f"bad arguments. {problems}"}, []
        return function(args)

    def _search(self, args: SearchArgs):
        found = search(
            self._conn,
            args.query,
            self._role,
            self._embedder,
            self._reranker,
            source=args.source,
        )
        # Weak results are hidden from the model, so it cannot build an answer on them.
        weak = found.reranked and found.hits and found.hits[0].score < NOT_FOUND_BELOW
        if weak or not found.hits:
            return {"results": [], "note": "nothing relevant was found"}, []
        results = [
            {"chunk_id": h.chunk_id, "title": h.title, "section": h.section, "text": h.content}
            for h in found.hits
        ]
        return {"results": results}, [h.chunk_id for h in found.hits]

    def _section(self, args: SectionArgs):
        hit = get_chunk(self._conn, args.chunk_id, self._role)
        if hit is None:  # missing and forbidden look the same
            return {"error": "no such chunk"}, []
        # All chunks of the same section, or the neighbours (one before, one
        # after) when the chunk has no section, in reading order.
        rows = self._conn.execute(
            "SELECT c.id, c.content FROM chunks c, chunks me"
            " WHERE me.id = %s AND c.document_id = me.document_id AND"
            " CASE WHEN me.section IS NULL THEN abs(c.ordinal - me.ordinal) <= 1"
            "      ELSE c.section = me.section END"
            " ORDER BY c.ordinal",
            (args.chunk_id,),
        ).fetchall()
        parts, size = [], 0
        for chunk_id, content in rows:
            # Stop adding once the text gets long, but always keep the chunk that was asked for.
            if size + len(content) > SECTION_LIMIT and chunk_id != args.chunk_id:
                continue
            parts.append({"chunk_id": chunk_id, "text": content})
            size += len(content)
        result = {"title": hit.title, "section": hit.section, "parts": parts}
        return result, [part["chunk_id"] for part in parts]

    def _threshold(self, args: ThresholdArgs):
        result = approval_for(args.amount_cad)
        # Point at the policy text, so the answer can cite what the code applied.
        row = self._conn.execute(
            "SELECT c.id, c.content FROM chunks c JOIN documents d ON d.id = c.document_id"
            " WHERE d.source_path = 'policies/purchasing-approval-policy.md'"
            " AND c.section = 'Approval thresholds' AND %s = ANY(d.allowed_roles)"
            " ORDER BY c.ordinal LIMIT 1",
            (self._role,),
        ).fetchone()
        if not row:
            return result, []
        return {**result, "source": {"chunk_id": row[0], "text": row[1]}}, [row[0]]
