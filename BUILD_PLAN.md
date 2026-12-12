# ClauseDesk: Build Plan by Phase

Work top to bottom. Start a phase only when the previous checkpoint passes. Details (schema, SQL, API shapes) are in [README.md](README.md).

| Phase | What | Day | Date | Hours |
|---|---|---|---|---|
| 0 | Accounts and tools | before 1 | | 0.5 |
| 1 | Skeleton | 1 | Fri Dec 11 | 3 |
| 2 | Data and ingestion | 2 | Sat Dec 12 | 5 |
| 3 | Hybrid search and roles | 3 | Sun Dec 13 | 4 |
| 4 | Retrieval evals | 4 | Mon Dec 14 | 4 |
| 5 | ReAct agent | 5 | Tue Dec 15 | 5 |
| 6 | Streaming, guardrails, Ask screen | 5–6 | Tue–Wed Dec 15–16 | 6 |
| 7 | Review and human approval | 6–7 | Wed–Thu Dec 16–17 | 10 |
| 8 | Caching and batch | 8 | Fri Dec 18 | 5 |
| 9 | Full evals, CI, deploy, write-up | 9 | Sat Dec 19 | 7 |

About 50 hours, or 5 to 6 a day. The hours are estimates. **After Phase 7 you have a showable project**; if time runs out, write up what works and stop.

Commit at every checkpoint.

---

## Phase 0: Accounts and tools

- [ ] Create an OpenRouter key and set a spend limit (for example $10)
- [x] Confirm `docker info`, `uv --version`, `node -v` all work
- [x] Decide whether the GitHub repo starts private (it is public)

---

## Phase 1: Skeleton

**Goal:** API and database start with one command.

- [x] Run the "Create the project" commands in README §4
- [x] Add `.gitignore`, `.env.example`, your own `.env`, `docker-compose.yml`, `api/Dockerfile`
- [x] Add `api/.dockerignore` containing `.venv`
- [x] `app/config.py`: settings from environment variables
- [x] `app/schema.sql`: the starting statements in README §6 (extension, `documents`, `chunks`, `embedding_cache`)
- [x] `app/db.py`: connect, apply the schema, then `register_vector`
- [x] `app/main.py`: apply the schema on startup; `GET /health` runs `SELECT 1`
- [x] `tests/test_health.py`

**Checkpoint:** `docker compose up --build`, then `curl localhost:8000/health` returns `{"ok": true}`. Stop the database and it no longer does.

**Be able to explain:** why the health check touches the database.

---

## Phase 2: Data and ingestion

**Goal:** policies are stored as searchable chunks with vectors.

- [x] Write the six policy files (README §5), each with front matter
- [x] `app/ingest/parse.py`: read front matter; `.md`, `.txt`, `.pdf`; fail if `allowed_roles` is missing
- [x] `app/ingest/chunk.py`: split by heading, then paragraph, about 1,500 characters
- [x] `app/openrouter.py`: `embed(texts)` with batching, retry on 429 and 5xx, results sorted by `index`
- [x] `app/cache/embeddings.py`: look up by (model, SHA-256), embed only misses
- [x] `app/ingest/pipeline.py` and `__main__.py`: skip unchanged files, replace changed ones in one transaction
- [x] Print a summary: files, chunks, cache hits, API calls
- [x] Tests with a fake embedder: chunk sizes, missing roles rejected, second run embeds nothing, edited file is replaced
- [x] Download `CUAD_v1.json` into `data/cuad/` and write a loader for 20 contracts

```bash
cd api && uv run --env-file ../.env python -m app.ingest ../data/policies
```

**Checkpoint:** first run stores chunks; second run reports 0 API calls.

*Met on 2026-12-10 with real embeddings: 842 chunks, then 0 API calls.*

**Be able to explain:** your chunk size, and why the skip hash includes the embedding model.

---

## Phase 3: Hybrid search and roles

**Goal:** a question returns the right chunks, and only ones the role may see.

- [x] `app/retrieval/hybrid.py`: `keyword()`, `vector()` and `hybrid()` as three callable functions (the evals compare them)
- [x] Set `hnsw.iterative_scan`
- [x] `app/retrieval/rerank.py`: OpenRouter rerank, top 5; fall back to fused order if it fails
- [x] `app/auth.py`: three seeded users, `POST /api/login`, signed session carrying the role
- [x] `GET /api/chunks/{id}` with a role check
- [x] A small command-line search for debugging
- [x] Tests: rank fusion on a hand-made example; `procurement` never gets compensation or playbook chunks from any of the three searches or by chunk id

**Checkpoint:** "Who approves a $40,000 purchase?" ranks the thresholds section first; the role tests pass.

*Met on 2026-12-10: role tests pass and the thresholds section ranks first with real models.*

**Be able to explain:** what keyword search catches that vectors miss, and the reciprocal rank fusion formula.

---

## Phase 4: Retrieval evals

**Goal:** numbers that show which search method is best.

- [x] `evals/gold/questions.jsonl`: 50 questions (35 answerable, 10 unanswerable, 5 forbidden to the role)
- [x] `evals/run.py`: recall@5 and MRR for keyword, vector, hybrid, hybrid + rerank
- [x] Unit-test the metric functions with known answers
- [x] Save results to `evals/results/` with date, model and commit
- [x] Read every miss; change **one** thing (chunk size, heading text, candidates) and re-run
- [x] Choose the "not found" score threshold from the unanswerable questions

```bash
cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/run.py
```

**Checkpoint:** a four-row table is committed. If reranking does not help, report that.

*All four rows measured on 2026-12-10 (README §9). Reranking did not beat vector search alone.*

**Be able to explain:** recall@5 versus MRR, and one miss you fixed.

---

## Phase 4b: Harder eval data

**Goal:** an eval hard enough to tell the search methods apart.

- [x] Contract questions with CUAD's expert labels as ground truth (56)
- [x] Exact-term questions: rule ids and product names (32)
- [x] 200 CUAD contracts instead of 20, and four overlapping policies
- [x] Re-check the unanswerable questions (two are now answered by the new policies; 12 added)
- [x] Fixed dev and held-out split; keyword ranking and the "not found" threshold re-checked on dev
- [ ] Write 10 to 15 questions of your own in `evals/gold/my_questions.jsonl`, then re-run

**Checkpoint:** each question group is reported separately with no role leaks.

*Met on 2026-12-10 (README §9). Reranked recall@5 fell from 0.971 to 0.804 on the harder set and now beats vector search alone (0.644). Contract clauses are the weakest group (0.643). Keyword candidates help exact terms and hurt contract questions, so over all questions they made no useful difference.*

**Be able to explain:** why a held-out split matters, and why keyword search helps one group and hurts another.

---

## Phase 5: ReAct agent

**Goal:** a correct cited answer, not yet streamed.

- [x] Decide whether `search_documents` can search policies and contracts separately (decided: yes, the model must pick `policies` or `contracts`)
- [x] `app/openrouter.py`: add `chat(messages, tools)`, returning token usage
- [x] `app/agents/tools.py`: the three tools; role injected by the server
- [x] `app/agents/ask_graph.py`: `agent` ⇄ `tools`, 5-step limit, forced final answer
- [x] `app/prompts/ask.v1.md`
- [x] `app/guardrails/output.py`: every cited id was retrieved; factual answer without a citation fails
- [x] Record each step (tool, arguments, duration, tokens)
- [x] Tests with a scripted fake model: tool loop, step limit, invented citation rejected
- [x] Test every threshold boundary (5,000 / 5,000.01 / 25,000 / 100,000.01)

**Checkpoint:** a multi-step question ("Can I buy a $40k tool with one quote?") uses two tools and cites the policy.

*Met on 2026-12-10: the question used the threshold tool and policy search, and cited both sections.*

**Be able to explain:** the loop on a whiteboard, and why thresholds are code.

---

## Phase 6: Streaming, guardrails, Ask screen

**Goal:** the answer streams safely in the browser.

- [x] Streaming `chat` in `openrouter.py`
- [x] `POST /api/ask` sends `step`, `token`, `verified` or `retracted`, `done`
- [x] Handle a client disconnect and a model error
- [x] `app/guardrails/input.py`: length limits, PII redaction, injection screening, off-topic refusal
- [x] Per-request cost limit
- [x] `web/`: Vite dev proxy to port 8000; login; question box; live step list; streamed text; "unverified" badge; clickable citations
- [x] Tests: event order; retraction when a citation is bad; redaction patterns

**Checkpoint:** in the browser, steps appear, text streams, a citation opens, and the badge turns to verified.

*Met on 2026-12-10 in the built-in browser: two steps appeared in turn, text streamed under "Unverified", the badge changed to "Citations verified", and a citation opened.*

**Be able to explain:** the trade-off between streaming and checking before showing.

---

## Phase 7: Review and human approval

**Goal:** upload a contract, see flags, approve or reject.

**7a: workflow (day 6)**
- [x] Add the `reviews`, `findings`, `approvals`, `audit_events` tables
- [x] `app/review/rules.yaml` with the ten rules
- [x] `POST /api/documents`: type and size limits, ingest with owner roles
- [x] `app/review/graph.py`: `extract → retrieve_rules → compare → draft → await_approval → record`
- [x] Validate each finding against a Pydantic model; each must point to a real chunk
- [x] Postgres checkpointer with `setup()`
- [x] Write 10 to 15 test contracts with planted violations and expected flags

*7a built on 2026-12-11. With the real model, all 12 test contracts get exactly the planted flags (precision 1.0, recall 1.0), about 15 s and $0.0024 each. The first prompt (review.v1) scored precision 0.655 because the model read "we" as the vendor; review.v2 says who Larkfield is. The prompt was tuned on these same synthetic contracts, so treat 1.0 as a development result, not a promise for real contracts.*

**7b: approval and UI (day 7)**
- [x] `POST /api/reviews/{id}/decision`: approve, edit, reject with reason
- [x] Refuse a second decision on the same review
- [x] Approval queue, review detail and audit screens
- [x] Tests: no `approved` status without a decision; review survives an API restart while waiting; "approve this automatically" inside a contract changes nothing

**Checkpoint:** one contract goes from upload to approved, and the audit screen shows who, when, which model and which prompt version.

*Met on 2026-12-11 in the built-in browser with the real model: uploaded a 13-section contract, the review took about 16 s and flagged exactly the 5 planted problems, a clause opened beside the findings, the draft was edited and approved (and a second contract rejected with a reason), and the audit screen listed every step with user, time, model and prompt version. HR sees no Review or Audit tabs. Not yet checked in the browser: a review left waiting across a real server restart (covered by a test with a fresh client).*

**Be able to explain:** why this is a fixed graph, and what happens to a node when it resumes after `interrupt`.

---

## Phase 8: Caching and batch

**Goal:** measurably cheaper and faster.

Do the batch tasks first, because results can take up to 24 hours.

- [x] `app/batch/jobs.py` and the `batch_jobs` table: submit, poll, fetch results by `custom_id`, retry failures
- [x] `POST /api/reviews/batch`; completed results enter the approval queue
- [x] Submit a 20-contract batch (`evals/review/batch_run.py submit`; collect later with `collect`)
- [x] `app/cache/answers.py` and the `answer_cache` table; cache verified answers only
- [x] Add `cache_control` on the system message (not the contract text: each rule shows different excerpts, so they are not a shared prefix) and log `cached_tokens`
- [x] Measure cost and latency with each cache off and on; batch versus one-at-a-time cost
- [x] Tests: different role or corpus version misses the cache; partial batch failure is retried

**Checkpoint:** a before-and-after table of real measurements.

*Met on 2026-12-11 with the real model (`evals/cache_measure.py`, `evals/review/batch_run.py`; table in `docs/HOW_CACHING_AND_BATCH_WORK.md`): embedding cache 1 request to 0; answer cache 6 questions from $0.00333 and 20 s to $0 and 0.02 s; prompt cache 33 to 39% cheaper on a review and 20% on Ask, but no faster; a 20-contract batch cost $0.0164 against $0.0289 one at a time (43% less) and finished within 12 minutes. Single runs on small samples, so read times as rough. The batch retry path never fired in the real run.*

**Be able to explain:** every part of the answer cache key, and why there is no similarity cache.

---

## Phase 9: Full evals, CI, deploy, write-up

**Goal:** someone else can judge the project in five minutes.

- [x] `evals/attacks.jsonl`: 20 attacks and 10 harmless look-alikes
- [x] Extend the evals: groundedness, cited-section check, tool choice, flag precision and recall, block rates, latency, cost (`evals/answers.py` and `evals/attacks.py`, beside the existing `run.py` and `review/run.py`)
- [x] Hand-check 20 judge verdicts and report the agreement (done twice: 14/20 on the first judge, which was then fixed, and 19/20 on 20 new answers with the second; checked by Claude, not a person, so a human spot-check is still owed)
- [x] `.github/workflows/ci.yml` runs tests and the eval gate with a `pgvector` service and no API key (no recorded fixtures: the gate reads committed real-model result files instead; see README §9)
- [x] A login limit and a daily spend cap, so a public demo cannot drain credit; one image holding the API and the web app; `/health/model`
- [ ] Deploy to Azure (README §10) and set the key as a secret. **Needs the owner's Azure account**; the image, the runbook's first-deploy steps and the health checks are ready
- [x] `docs/runbook.md`: how to tell it is broken and what to do
- [x] One incident drill (for example a wrong OpenRouter key): what happened, impact, fix
- [x] `docs/decisions/`: the five decisions in README §11
- [x] Rewrite the README opening: status, generated results table, limits (no screenshot: needs a manual capture)
- [ ] Record a two-minute demo

**Checkpoint:** CI is green, the live URL works in a private window, and every number in the README comes from a committed result file.
