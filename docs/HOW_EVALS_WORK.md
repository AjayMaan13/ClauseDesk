# How the retrieval evals work (Phase 4)

An eval answers "is this search any good?" with numbers instead of a feeling. We write down questions whose right answers we already know, run every search method on them, and score the results.

Run it (repeat runs cost nothing because embeddings and rerank scores are cached):

```bash
cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/run.py
```

## The result on all 125 answerable questions

| Method | recall@5 | MRR@10 |
|---|---|---|
| keyword | 0.360 | 0.279 |
| vector | 0.644 | 0.497 |
| hybrid | 0.628 | 0.472 |
| hybrid + rerank | 0.804 | 0.754 |

And **role leaks: 0** for every method: no search ever returned a document the role may not read.

## The two scores

- **recall@5:** of the sections a good answer needs, how many appear in the top 5 results? If a question needs 2 sections and the top 5 holds 1 of them, recall is 0.5.
- **MRR@10** (mean reciprocal rank): `1 / position` of the first useful result. First place scores 1.0, second 0.5, third 0.33, and nothing in the top 10 scores 0. Averaged over questions.

recall asks "did we find it?" MRR asks "how near the top?" A search can have good recall but bad MRR if the right chunk is always 4th.

## The files

| File | Job |
|---|---|
| `evals/gold/questions.jsonl` | 154 questions with known right answers (and some with none, to test "not found") |
| `evals/gold/my_questions.jsonl` | Yours. Still to be written: 10 to 15, in your own words, before you look at any results |
| `evals/metrics.py` | The scoring functions. No database, no network, easy to unit-test |
| `evals/run.py` | Builds the eval database, runs every method, prints tables, saves JSON to `evals/results/` |
| `evals/ablations.py` | Side experiments: change one thing, measure the difference |

`run.py` reads top to bottom: 1. questions, 2. check the gold set, 3. run and score, 4. summaries, 5. output, 6. the command.

## Ideas worth being able to explain

**Dev and test split.** Half the questions (`dev`) are for tuning: we look at their misses and adjust the chunking or the "not found" cut-off. The other half (`test`) is held out and never tuned on. If we only reported dev numbers, we could have just fitted the search to those questions. The test numbers are the honest ones.

**Separate question groups.** Policy questions, contract questions and exact-term questions are reported separately. Averaging them hides real differences: keyword search helps exact terms but hurts contract questions.

**`check_gold`.** Before running, the script checks that every section the gold file expects really exists and that the role may read it. A typo in the gold file would otherwise look like a search failure.

**The "not found" cut-off.** Some questions have no answer in the documents. If the best reranker score is below `NOT_FOUND_BELOW` (0.25), the app says "not found" instead of guessing. The cut-off is chosen on dev questions, then measured on test, for the same reason as the split above.

**Honest reporting.** The README says reranking did not beat vector search on the easy set, and only did on the harder set. That is what the numbers showed, so that is what it says.

## Where to look when something is wrong

| Symptom | Look at |
|---|---|
| "gold set does not match the documents" | the section name in the gold file, or the role's access |
| Role leaks above 0 | stop and fix this first: the `WHERE ... = ANY(allowed_roles)` line in `hybrid.py` |
| Rerank row raises "reranking failed" | the OpenRouter key or credit; an eval will not silently use fused results |
| A number changed between runs | `evals/results/*.json` records the commit, the models and the chunker version |

## Check yourself

1. A search returns the right chunk 4th for every question. What are its recall@5 and MRR@10?
2. Why are the dev and test questions kept apart?
3. Why does the eval refuse to run when `check_gold` finds a problem, instead of just counting a miss?
4. Why is "role leaks: 0" reported next to the quality numbers?
5. You write your 12 questions in `my_questions.jsonl`. Why should you do it before looking at search results?

<details>
<summary>Answers</summary>

1. recall@5 is 1.0 (it is in the top 5). MRR@10 is 0.25 (1 / 4).
2. Tuning on a set makes it look better than it really is. The held-out half shows how the search does on questions nobody tuned for.
3. A miss caused by a typo in the gold file would be blamed on the search, and you might "fix" the wrong thing.
4. A search that is accurate but leaks a forbidden document is worse than useless here. Quality and safety are both required.
5. If you have seen the results, you will unconsciously write questions that the search handles. Writing blind gives an honest test.
</details>
