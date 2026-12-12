# Incident drill: wrong OpenRouter key

**Type:** a deliberate drill on a local copy, not a real outage. Date: 2026-12-11.

## What I did

Started a temporary copy of the API (port 8013, the real database) with `OPENROUTER_API_KEY` set to a made-up value, then did what a user would: checked `/health`, signed in, asked "Who approves a 40k purchase?".

## What happened

| Where | What it showed |
|---|---|
| `GET /health` | `{"ok": true}`. **Green.** |
| The ask stream | one event: `The model service failed. Please try again.` |
| The server log | the cause: `OpenRouterError: HTTP 401: {"error":{"message":"User not found."}}` |

## Impact

Every question and every review would fail, for everyone, while the health check kept saying the service was fine. A platform that restarts a container only when `/health` fails would never have noticed. The user-facing message does not say what is wrong (on purpose: no internals in the browser), so the only place to learn the cause is the log.

## Cause

Not the key itself: the gap is that `/health` checks only the database. Nothing checked the one dependency whose failure breaks every feature.

## Fix

Added `GET /health/model` (`app/main.py`): one tiny embedding request, remembered for 60 seconds so a monitor or a stranger cannot run up cost. It returns 503 when the model service rejects us. Test: `tests/test_health.py::test_model_health_follows_the_model_service`. The runbook now says to point an uptime monitor at it and what each log line means (`401` key, `402` balance, `5xx` provider).

## What it did not fix

- Nothing alerts. Someone has to look at the monitor.
- The drill used one failure. A key with no balance (`402`), a provider outage, and a rate limit each look different in the log and were not drilled.
- I did not time how long a real person would take to find the cause from the browser message alone; I knew where to look.
