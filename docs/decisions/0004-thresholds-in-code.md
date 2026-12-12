# 4. Approval thresholds live in code, not in the model

**Status:** accepted (Phase 5)

## Context

The purchasing policy says who approves a purchase by its total value: up to 5,000 CAD a manager, up to 25,000 a director, up to 100,000 a vice president, above that the CFO. Models are unreliable at boundary arithmetic ("is 25,000.01 above 25,000?") and at adding up a multi-year commitment.

## Decision

A tool, `check_approval_threshold` (`app/agents/tools.py`), holds the table and does the comparison with exact decimals. The system prompt tells the model to call it for any purchase amount and never to work out the approver itself. A test (`test_code_matches_the_policy_document`) reads the policy markdown and fails if the code's table and the document's table disagree.

## Why

Money arithmetic should be testable. The tool has boundary tests (5,000 against 5,000.01, and so on) and refuses a zero, negative, infinite or non-numeric amount. The model's job is only to find the amount and explain the result.

## Consequences

- A policy change needs two edits (the document and the table), and the test makes it impossible to forget one.
- The model can still ignore the instruction and answer from the document. The eval records which tool was used first, and the answer check requires a citation, but nothing in code forces the tool call.
- Review rules are the same idea: whether a finding is *flagged* is decided by `judge()` from the verdict and the rule's `if_missing` setting, not by the model.
