# How search and roles work (Phase 3)

Given a question and a user's role, return the five best chunks the role may read.

Try it (the first command needs your API key, the second does not):

```bash
cd api
uv run --env-file ../.env python -m app.retrieval "Who approves a \$40,000 purchase?" --role procurement
uv run python -m app.retrieval "annual leave" --role hr --mode keyword
```

## The picture

```
question: "Who approves a $40,000 purchase?"      role: procurement
   │
   ├─► keyword()   words match, top 20     ─┐
   │   (Postgres full-text search)          ├─► fuse() ─► top 20 ─► rerank() ─► top 5
   └─► vector()    meaning matches, top 20 ─┘   (RRF)               (reranker)
       (embedding of the question)

Every query has:  WHERE <role> = ANY(allowed_roles)
```

Files: `app/retrieval/hybrid.py` (the searches and fusion), `rerank.py`, `search.py` (the whole chain).

## The ideas

**Keyword search** finds chunks that contain the question's words. It is great for exact things like "R-114" or "Net 45", because those words are in the text. It fails when the document says "authorize" and the question says "sign off".

**Vector search** compares meaning. The question becomes 1,536 numbers, and we return the chunks whose numbers point in the most similar direction. It handles "sign off" vs "authorize", but it can miss an exact code that has no meaning to speak of.

**Hybrid** runs both and merges them with *reciprocal rank fusion*: each chunk gets `1 / (60 + position)` points from every list it appears in. A chunk that both searches like beats a chunk only one likes. Because only positions count, the two different score scales never need comparing.

**Reranking** is a third, slower opinion. The reranker reads the question and a chunk together and scores how well the chunk answers it. We only give it the top 20, and if it fails we fall back to the fused order.

**"Not found" threshold** (`NOT_FOUND_BELOW = 0.25` in `search.py`): if even the best reranked score is low, the question is probably not covered by the documents, and the agent (Phase 5) says so instead of guessing.

## Roles: how a user's role is decided

1. The user logs in (`POST /api/login`). `auth.py` checks the password and returns a signed token holding the role.
2. Later requests send the token back. `current_user()` verifies the signature and reads the role.
3. The role goes into the SQL `WHERE` clause. The role is **never** taken from the request body, because anyone can type anything there.

Opening a citation (`GET /api/chunks/{id}`) uses the same filter and returns 404 for a forbidden chunk, exactly as for a chunk that does not exist, so a user cannot even learn that it exists.

## Where to look when something is wrong

| Symptom | Look at |
|---|---|
| Right chunk missing from keyword results | the words may not match: try `--mode vector` |
| Exact code or name not found by vector | expected; that is what keyword is for |
| A forbidden chunk shows up | the `WHERE ... = ANY(d.allowed_roles)` line in the query |
| Fewer than 20 vector results | `hnsw.iterative_scan` in `vector()` |
| "login is not configured" | `SESSION_SECRET` (32+ characters) and `DEMO_PASSWORD` in `.env` |

## Check yourself

1. Give one question keyword search answers better than vector search, and one for the reverse.
2. In the fusion example, why does a chunk found by both searches win?
3. Why is the role filter inside the SQL instead of filtering the results in Python afterwards?
4. Why does `/api/chunks/{id}` return 404, not 403, for a forbidden chunk?
5. Why does the role come from the token and not from the request?

<details>
<summary>Answers</summary>

1. Keyword: "What does rule R-114 say?" (an exact id). Vector: "Can I sign off on a big spend?" (the policy says "approve" and "purchase").
2. It collects points from two lists, so even at middle positions it beats a chunk that only one list ranked well.
3. If the filter lives in Python, a new query that forgets it leaks data. In the SQL it is part of the query, and it also keeps forbidden chunks from using up the top-20 slots.
4. 403 says "this exists but you may not see it". 404 gives away nothing.
5. The body is typed by the browser, so a user could write any role. The token is signed with a secret only the server has.
</details>
