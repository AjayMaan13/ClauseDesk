# How Ask works (Phases 5 and 6)

Ask takes a question and a login, lets an AI agent search the documents, and streams back a cited answer.

Try the agent from the terminal, then in the browser:

```bash
cd api && uv run --env-file ../.env python -m app.agents "Can I buy a \$40k tool with one quote?" --role procurement
```

## One question, start to finish

```
browser                      server (FastAPI)                         OpenRouter / Postgres
───────                      ────────────────                         ─────────────────────
POST /api/ask  ──────────►   main.py   checks the login token → role
(question + token)           sse.py    event_stream()
                             ask_graph.py ask_events()
                               1. screen_question()     input guardrail (input.py)
                               2. AskAgent graph:
                                    call_model ─────────────────────► model decides: use a tool?
        ◄── step ──────────      run_tools   → tools.py ────────────► search / read / threshold
                                    call_model ─────────────────────► model writes the answer
        ◄── token, token ──     (text streams while it is written)
                               3. check_answer()        output guardrail (output.py)
        ◄── verified ──────  (or retracted)
        ◄── done ──────────  totals
```

## Phase 5: the agent (`app/agents/`)

**ReAct** means Reason + Act. The model reasons about what it needs, acts by calling a tool, reads the result, and repeats until it can answer. `ask_graph.py` draws this as a LangGraph graph with two nodes and a loop:

- `call_model`: send the conversation to the model. It either answers or asks for tools.
- `run_tools`: do what it asked, add the results to the conversation, go back to `call_model`.

The loop ends when the model answers without asking for a tool, or when a limit is hit (5 tool calls or $0.02), at which point tools are switched off.

The three tools (`tools.py`):

| Tool | Does |
|---|---|
| `search_documents` | hybrid search + rerank (Phase 3), filtered by the user's role |
| `get_section` | reads the whole section around a result that looks cut off |
| `check_approval_threshold` | who approves a purchase of this size: **plain code**, not the model's guess |

State (`State` in `ask_graph.py`) is the graph's memory: the messages so far, steps used, cost, the set of chunk ids the answer may cite, and a trace for debugging.

**`TextRelay`** is the one tricky helper. While the model streams, we pass text to the browser at once, except text that might turn out to be the word `NOT_FOUND`, which the browser must never show. It holds back text while it could still become `NOT_FOUND`, and releases it as soon as it cannot.

## Phase 6: streaming, guardrails, the screen

**Streaming** uses server-sent events: one long HTTP response that the server keeps writing small messages into (`sse.py` explains the format). Events: `step`, `token`, `reset`, then `verified`/`retracted`/`blocked`, then `done`. The model client (`openrouter.py`, `stream()`) reassembles the model's tiny fragments, including tool calls that arrive a few characters at a time.

**Guardrails:** see [HOW_GUARDRAILS_WORK.md](HOW_GUARDRAILS_WORK.md).

**The screen** (`web/src/`):

| File | Job |
|---|---|
| `sse.ts` | reads the stream by hand (the browser's `EventSource` can only send GET requests) |
| `answer.ts` | the rules for what is on screen: a function `apply(answer, event) → new answer` |
| `api.ts` | the three requests: login, open a citation, ask |
| `Ask.tsx` | the question box, Stop button, and the logic that sends a question |
| `AnswerCard.tsx` | the steps, the text with numbered citation buttons, the totals |
| `SourcePanel.tsx` | the side panel showing the cited text |
| `Login.tsx`, `App.tsx` | sign in, keep the token in `sessionStorage` (gone when the tab closes) |

**Disconnecting:** if the browser goes away or Stop is pressed, the request is cancelled, `events.close()` runs, and the agent makes no further model calls. A test confirms it.

## Where to look when something is wrong

| Symptom | Look at |
|---|---|
| Answer is "I could not find that" for a normal question | the search results first (`python -m app.retrieval`), then `NOT_FOUND_BELOW` |
| "I could not produce an answer backed by the documents" | the model cited an id it never retrieved: see the server log's "reason" |
| Text appears, then vanishes | a `retracted`, `reset`, `error` or Stop: see `answer.ts` |
| Nothing streams, then everything arrives at once | a proxy buffering the response (`X-Accel-Buffering: no` in `main.py`) |
| Wrong approver for a purchase | `THRESHOLDS` in `tools.py` (a test checks it against the policy text) |

## Check yourself

1. In your own words: what does the agent loop do, and what ends it?
2. Why is `check_approval_threshold` plain code and not left to the model?
3. Why does the server send `reset` when the model streamed some text and then called a tool?
4. Why can the browser not use `EventSource` here?
5. The user closes the tab mid-answer. What stops the model spending money?

<details>
<summary>Answers</summary>

1. It asks the model what to do; if the model wants a tool the loop runs it and asks again with the result. It ends when the model answers without a tool, or at 5 tool calls or $0.02.
2. Models can get comparisons like "is 25,000 over the limit?" wrong, and a wrong approver is a wrong answer. Code is exact and testable.
3. Text like "Let me check..." streamed before the tool call was not the answer, so the browser must remove it.
4. `EventSource` only sends GET requests, and the question and the login token need a POST with a body and headers.
5. The browser cancels the request, FastAPI's `finally` block calls `events.close()`, and the agent stops before its next model call.
</details>
