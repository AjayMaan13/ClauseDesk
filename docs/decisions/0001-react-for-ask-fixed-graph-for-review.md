# 1. ReAct for Ask, a fixed graph for Review

**Status:** accepted (Phases 5 and 7)

## Context

ClauseDesk does two jobs. Ask answers open questions ("Who signs off a $40k tool?", "How much notice does this contract need?"). Review checks one uploaded contract against ten rules and drafts a reply.

## Decision

- **Ask is a ReAct loop** (`app/agents/ask_graph.py`): the model decides which tool to call (search policies, search contracts, read a section, check an approval threshold), reads the result, and repeats, up to 5 tool calls and $0.02 per question.
- **Review is a fixed graph** (`app/review/graph.py`): `extract -> retrieve_rules -> compare -> draft -> await_approval -> record`. The model never chooses the next step.

## Why

A question like "A vendor wants 120 days' notice and a 3-month cap, is that fine?" needs a different set of lookups every time, so the model has to choose. A compliance review must do the same steps in the same order for every contract, so that two reviews can be compared and one can be audited later. A fixed graph also lets code, not the model, decide what gets flagged (`judge()` in `graph.py`).

## Consequences

- Ask has a trace of every tool call, and its limits (steps, cost) are enforced in code.
- Review costs the same each time: ten model questions and one draft. It was easy to batch for exactly that reason (Phase 8): the ten questions are known before the model is called.
- Ask can take a wrong path (the eval measures how often it searches the wrong source first). Review cannot, but it cannot adapt either: a clause the search did not surface is reported "missing" and flagged for a person.

## What would change this

If review needed to follow cross-references between clauses ("see Schedule B"), a fixed ten-question pass would not be enough, and a bounded agent step inside one node would be worth trying.
