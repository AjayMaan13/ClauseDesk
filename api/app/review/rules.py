"""The contract rules a review checks, loaded from rules.yaml."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

RULES_FILE = Path(__file__).with_name("rules.yaml")


class Rule(BaseModel):
    id: str
    text: str
    severity: Literal["high", "medium", "low"]
    query: str
    if_missing: Literal["flag", "ok"]


def load_rules() -> list[Rule]:
    return [Rule.model_validate(item) for item in yaml.safe_load(RULES_FILE.read_text())]
