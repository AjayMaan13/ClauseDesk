"""The three things the Ask agent can do.

The user's role is fixed when the toolbox is built. The model never supplies it.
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
    try:
        amount = Decimal(str(amount_cad))
    except InvalidOperation:
        raise ValueError("amount must be a number") from None
    if not amount.is_finite() or amount <= 0:
        raise ValueError("amount must be a positive number")
    for limit, approver, requirements in THRESHOLDS:
        if limit is None or amount <= limit:
            return {"approver": approver, "requirements": requirements}


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    source: Literal["policies", "contracts"]


class SectionArgs(BaseModel):
    chunk_id: int = Field(ge=1, le=2**63 - 1)


class ThresholdArgs(BaseModel):
    amount_cad: float = Field(gt=0, allow_inf_nan=False)


def _tool(name: str, description: str, args: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args.model_json_schema(),
        },
    }


DEFINITIONS = [
    _tool(
        "search_documents",
        "Search company documents. source is 'policies' for company rules or"
        " 'contracts' for the text of particular agreements.",
        SearchArgs,
    ),
    _tool("get_section", "Read the whole section around a search result.", SectionArgs),
    _tool(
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

    def run(self, name: str, arguments: dict) -> tuple[dict, list[int]]:
        """Return the result for the model and the chunk ids it may now cite."""
        tools = {
            "search_documents": (SearchArgs, self._search),
            "get_section": (SectionArgs, self._section),
            "check_approval_threshold": (ThresholdArgs, self._threshold),
        }
        if name not in tools:
            return {"error": f"there is no tool called {name}"}, []
        schema, function = tools[name]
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
        # The chunk's whole section, or its neighbours when it has none.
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
