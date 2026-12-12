# Runbook

How to tell ClauseDesk is broken, and what to do. Written for one person running a small demo, not for a team on call.

## Is it up?

| Check | Healthy | Meaning when it fails |
|---|---|---|
| `GET /health` | `{"ok": true}` | **The database is unreachable.** Everything else fails too. |
| `GET /health/model` | `{"ok": true}` | **The model service rejects us.** The database is fine, but every question and review fails. One tiny embedding request, remembered for 60 seconds. |
| Sign in, ask "Who approves a $40k tool?" | a cited answer in a few seconds | A user-level end-to-end check. |

Point the hosting platform's probe at `/health`, and an uptime monitor at `/health/model`. `/health` alone is not enough: with a wrong key or an empty balance it stays green while every question fails (found in the incident drill, `docs/incidents/2026-12-11-wrong-openrouter-key.md`).

## What users see, and what it means

| Symptom | Likely cause | Look at | Do |
|---|---|---|---|
| "The model service failed. Please try again." on every question | key wrong, balance empty, or provider outage | server log: `OpenRouterError: HTTP 401` (key), `HTTP 402` (balance), `HTTP 5xx` or `gave up after 4 attempts` (provider) | 401: fix `OPENROUTER_API_KEY` (a secret, not in the image) and restart. 402: add credit. 5xx: wait; the client already retries 4 times |
| "the daily demo budget is used up" (HTTP 429) on ask or review | the rolling 24-hour cap was reached | `SELECT sum(cost_usd) FROM usage_log WHERE at > now() - interval '24 hours'` | If it is traffic you expect, raise `DAILY_BUDGET_USD` and restart. If not, someone is using the demo: change `DEMO_PASSWORD` and `SESSION_SECRET` (this signs everybody out) |
| Login says "too many wrong passwords" (429) | 5 wrong passwords from one address in 15 minutes | the counts are in memory | Wait 15 minutes, or restart the app (this clears them) |
| A review stays `processing` for more than a couple of minutes | the server restarted while it ran (it is a background task) | `SELECT id, created_at FROM reviews WHERE status = 'processing'` | Restarting marks such reviews `failed` at startup. Upload the contract again |
| A bulk review stays `submitted` | OpenRouter is still working; a batch can take up to 24 hours | `GET /api/batches/{id}`, then `POST /api/batches/{id}/refresh` | Nothing polls for you: call refresh |
| A bulk review stays `finishing` for an hour | the server was killed in the middle of finishing it | `SELECT id, status FROM batch_jobs` | `UPDATE batch_jobs SET status = 'submitted' WHERE id = N`, then refresh. Reviews already finished are skipped |
| An answer says it could not be backed by the documents | the output check withdrew it (no valid citation) | the "Answers withdrawn" number in the README | Not a fault. Ask more precisely |
| Review/audit tabs missing | the user is `hr` | `app/auth.py` | By design: only legal and procurement review contracts |

## Where the logs are

- Locally: `docker compose logs -f api`.
- On Azure Container Apps: Log stream in the portal, or the Log Analytics workspace attached to the environment.
- Errors from the model service are logged with the HTTP status. Nothing in the browser describes the internals on purpose.

## Changing a secret

`OPENROUTER_API_KEY`, `DEMO_PASSWORD` and `SESSION_SECRET` are environment variables (secrets in the platform), never in the image or the repository. Changing `SESSION_SECRET` signs every user out. Also set a spend limit on the OpenRouter key itself: the app's daily cap is a second line, not the first.

## Rolling back

Redeploy the previous image tag. The schema only ever adds tables (`CREATE ... IF NOT EXISTS`), so an older image runs against a newer database.

## First deploy: load the documents

A new database is empty. Once, from a machine that can reach it, with `DATABASE_URL` and the key set: `cd api && uv run python -m app.ingest` (the 10 policies; this calls the embedding API, a few cents). The 510 CUAD contracts are optional: download them into `data/cuad/` first (see the README).

## Known gaps

- Login limits and the restart sweep assume **one** server process.
- Nothing alerts you; you have to look. An uptime monitor on `/health/model` is the cheapest fix.
- Backups are the database host's job; none are configured here.
