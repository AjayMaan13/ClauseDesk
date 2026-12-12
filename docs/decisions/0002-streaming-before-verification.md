# 2. Stream the answer before it is verified

**Status:** accepted (Phase 5)

## Context

Every answer must cite the chunks it came from, and each citation must be one the agent really retrieved (`app/guardrails/output.py`). That check needs the finished answer. Streaming shows words as they are written.

## Decision

Stream tokens at once, mark the text **Unverified** in the browser, then send one closing event: `verified` (with the checked sources) or `retracted` (the browser removes the text). A "not found" answer is held back by `TextRelay` so the word `NOT_FOUND` is never shown.

## Why

Most of the wait is tool use, so the live list of steps is what shows progress early. For short answers the first text arrives only a little before the last, so the gain is modest. The cost of showing text early is that a user may read a sentence that is then withdrawn.

## Alternatives

- **Buffer until verified.** Safer, no retractions, but the screen is empty until the end. Rejected because the step list already makes the wait visible.
- **Verify each sentence as it streams.** Citations arrive after the sentence they support, so this is harder and was not worth it.

## Consequences

- The page must handle `retracted` (it does, tested in `web/tests/stream.test.ts`).
- In the measured run, answers withdrawn by the output check are counted in the README results, so the cost of this choice is visible.
- A user who copies the text before it is verified can keep a withdrawn answer. The "Unverified" label is the only protection.
