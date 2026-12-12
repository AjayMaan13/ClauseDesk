# How caching and batch work (Phase 8)

Phase 8 makes ClauseDesk cheaper and faster in four ways. Three are caches; one is a different way of sending work.

| What | Saves | Where | Safe because |
|---|---|---|---|
| Embedding cache | an embedding call for text we already embedded | `app/cache/embeddings.py` (Phase 2) | the key is the model plus a hash of the text |
| **Answer cache** | the whole Ask run for a question we already answered | `app/cache/answers.py` | the key has five parts; only verified answers are stored |
| **Prompt cache** | about a third of the cost of the model's input | `with_prompt_cache` in `app/openrouter.py` | the provider checks that the cached text is identical |
| **Batch** | about half the price of the review's model calls | `app/batch/jobs.py` | a person still decides every review |

## 1. The answer cache

Asking a question costs a few model calls and several seconds. If the same question was already answered and **verified** (it cited real sources, passed the output check), we can hand back the same answer.

The cache key is a hash of five things. If any one differs, it is a miss:

| Part | Why it is in the key |
|---|---|
| question | trimmed, lower-cased, extra spaces removed. Nothing cleverer (see below) |
| role | what you may read decides what you may be told. Procurement never gets legal's cached answer |
| corpus version | a hash of every document **this role can read**. Add or change one and old answers stop matching. An HR-only document does not disturb procurement's answers |
| prompt version | a new prompt may answer differently |
| model | so may a new model |

The question is stored only as part of that hash, and it is the **redacted** question (an email address was already replaced with `[EMAIL]`), so personal data never reaches the cache table.

Only `answered` results are stored. A refusal, a retracted answer, a "not found" or a blocked question is never cached. And when an answer comes out of the cache, we still check that every source it cites exists and that this role may read it. If not, it is a miss.

### Why there is no "similar question" cache

The tempting version compares embeddings: if a new question is close enough to an old one, reuse the answer. It fails in exactly the places that matter. "Contracts over $10k need a director" and "contracts under $10k need a director" are almost the same to an embedding and have opposite answers. A wrong cached answer is worse than a slow right one, so we only reuse an answer for the same question after trivial clean-up.

## 2. The prompt cache (provider side)

Every Ask or review request starts with the same things: the tool definitions and the system message. Anthropic's models can remember such a prefix for about five minutes and charge much less to read it again. We turn it on by marking the system message with `cache_control: {"type": "ephemeral"}` (`with_prompt_cache`), and we log `cached_tokens` from the response so we can see it working.

Two things worth knowing:

- **It is the system message and tools that are cached, not the contract text.** The build plan first said "contract text". But the model sees *different* excerpts for each of the ten rules, so there is no shared contract prefix. Putting the whole contract in front of every question would send far more tokens in total (a 35-chunk contract is thousands of tokens, ten times over). I did not build or measure that version.
- **A prefix under about 512 tokens (for this model) is not cached.** Ours is well above that: the tool definitions alone are several hundred tokens.

## 3. Batch review

A normal review asks the model ten questions in a row (one per rule). A **batch** sends the questions for many contracts in one request. It is about half the price, but the answers can take up to 24 hours. So it is for bulk work, never for a live demo.

The life of a batch (`app/batch/jobs.py`):

1. **prepare**: create a `batch_jobs` row and one review per contract. Fast, no model.
2. **submit**: for each contract find each rule's clauses (the same search as a normal review), then send one request per rule. Each carries a `custom_id` like `review-7-CT-04`. This takes a while, so the API does it in the background.
3. **refresh**: ask OpenRouter if it is finished. If not, nothing changes. If so, store every answer by `custom_id`, then finish each review.
4. **finish**: ask again, **one request each, only for the questions that failed** (an error, an unreadable answer, or no result), then run the normal last steps: draft the reply and pause for a person.

So a batch result lands in the same approval queue as any other review. Nothing is approved by the batch.

Things that were learned by testing against the real service:

- A `custom_id` may only contain letters, digits, `_` and `-`. The first version used `review-7:CT-04` and was rejected.
- The batch service **rejects** our `data_collection: deny` setting and keeps requests and results for 30 days. So the API refuses to batch a contract that a user uploaded; only synthetic or public contracts are allowed. That check is `jobs.prepare`.
- Results carry token counts but not a cost per question, only a total for the batch. We share the total out by tokens, so per-question costs are approximate.

What is not built, on purpose: nothing polls for you. You call `POST /api/batches/{id}/refresh` (or `python -m app.batch refresh ID --wait`). And if the server is killed in the middle of finishing a batch, the job can stay in `finishing` until someone resets it by hand. An ordinary error puts it back to `submitted`, so the next refresh retries.

## 4. What it measured

Real model (`anthropic/claude-haiku-5.5`), one run each, by `evals/cache_measure.py`. Cost and token counts are reliable; times are noisy, so read the seconds as rough.

| | Off / empty | On / full | Change |
|---|---|---|---|
| **Embedding cache**: 16 texts | 1 request, 0.40 s | 0 requests, 0.02 s | no API call |
| **Answer cache**: 6 questions | 12 model calls, $0.00333, 20.3 s | 0 model calls, $0, 0.02 s | all 6 served from the cache |
| **Prompt cache**: one contract review | $0.002685, 0 of 16,915 tokens cached | $0.001810 first time (9,945 cached), $0.001636 the second (11,624 cached) | 33% and 39% cheaper |
| **Prompt cache**: 6 questions, no answer cache | $0.003369, 0 of 22,238 tokens cached | $0.002702, 12,329 of 25,087 cached | 20% cheaper |

Prompt caching saved money but **not** time: a review took about 15 to 16 seconds with it on or off, because most of the time is spent writing the answer, not reading the prompt.

**Batch versus one at a time**: the same 20 test contracts (12 the prompt was tuned on, 8 it never saw), both with prompt caching on.

| | One at a time | Batch | Change |
|---|---|---|---|
| Model cost, 20 contracts | $0.02889 | $0.01640 | 43% cheaper |
| Time | 4.7 minutes in a row (14 s per contract) | done within 12 minutes of being sent (it may take up to 24 hours) | slower, but nobody waits on it |
| Flags | 20 of 20 exact | 20 of 20 exact | same |
| Questions asked again | n/a | 0 of 192 | no failures happened |

The batch cost includes the draft replies, which are still written one at a time, so the saving on the batched part alone is a little bigger. Results are in `evals/results/2026-12-11-210936-review.json` and `2026-12-11-210938-batch.json`. A first two-question probe took about 15 minutes, so a short wait is not guaranteed even for a small batch.

The 8 new contracts were all flagged exactly right on the first try. That is encouraging but it is still a development result: they were written by the same hand from the same clause table, so a harder, held-out set is Phase 9's job.

The retry path (failed, unreadable and missing answers) happened **zero** times in the real run, so it is tested only with a fake batch service. It has never been exercised against a real failure.

Honest limits: six questions and one contract is a small sample. The answer-cache numbers are the best case (every question repeated); a real hit rate depends on how often people repeat questions, and the cache counts `hits` per answer so you can measure that.

## Questions to check you understood

1. Name the five parts of the answer-cache key and say what goes wrong if each one is left out.
2. Why is the corpus version computed for one role instead of for all documents?
3. Why are `not_found` answers and rejected answers not cached?
4. Why would a "similar question" cache give a wrong answer, and what does an exact match cost us instead?
5. What is cached by the prompt cache, and why not the contract text?
6. A batch finishes and three of its 192 answers are unreadable. What happens, and what does it cost to fix?
7. Why can an uploaded contract not be sent in a batch, when it can be reviewed normally?
8. A user clicks refresh twice at the same moment. Why are the reviews not finished twice?

## Answers

1. **Question**: otherwise any question gets any answer. **Role**: otherwise one role is shown what only another may read. **Corpus version**: otherwise an answer survives after its source document changed. **Prompt version** and **model**: otherwise a better prompt or model never gets used for questions already cached.
2. So that a document you cannot read does not disturb your cached answers. If it were global, every upload by legal would make every role's cache start again.
3. They did not pass the checks that make an answer trustworthy, and a refusal may be a fault in the moment. Caching one would repeat a mistake for everyone.
4. Opposite questions look alike to an embedding ("over" and "under"). Exact matching misses some repeats ("what is the limit" vs "what's the limit") but never serves a wrong answer.
5. The tool definitions and the system message, which every request repeats. The excerpts change per rule, so the contract is not a shared prefix.
6. Only those three questions are sent again, one request each, the normal way. The other 189 answers are kept. If one is still unreadable the review marks that rule `unclear` and flags it for a person.
7. OpenRouter keeps batch data for 30 days and does not accept our "do not keep my data" setting for batches. A normal review does use that setting.
8. The first refresh claims the job with `UPDATE ... WHERE status = 'submitted'`. Only one update can match, so the second refresh sees `finishing` and returns.
