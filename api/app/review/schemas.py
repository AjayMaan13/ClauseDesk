"""The shapes of data in a review. Pydantic checks them, so a model that answers
in the wrong shape is caught here instead of corrupting the database."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class FindingReport(BaseModel):
    """What the model says about one rule."""

    verdict: Literal["ok", "violation", "missing", "unclear"]
    chunk_id: int | None = Field(
        default=None, description="Id of the excerpt that shows the clause (the number in [c:12])"
    )
    explanation: str = Field(
        min_length=1, max_length=600, description="One or two sentences, quoting the key words"
    )


class DraftReport(BaseModel):
    """The model's draft reply to the vendor."""

    draft: str = Field(min_length=1, max_length=3000)


class DecisionBody(BaseModel):
    """What a person sends: approve, edit or reject. The server adds who they are."""

    decision: Literal["approve", "edit", "reject"]
    reason: str | None = Field(default=None, max_length=1000)
    edited_draft: str | None = Field(default=None, max_length=3000)

    @model_validator(mode="after")
    def needs_its_extras(self):
        if self.decision == "reject" and not (self.reason or "").strip():
            raise ValueError("a rejection needs a reason")
        if self.decision == "edit" and not (self.edited_draft or "").strip():
            raise ValueError("an edit needs the edited draft")
        return self


class Decision(DecisionBody):
    """A decision with its author. The author comes from the login token, never the request."""

    user: str
