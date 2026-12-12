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
| `evals/gold/my_questions.jsonl` | 15 questions, written by Claude Sonnet 5.5 at the owner's request before looking at results. Not the owner's own words |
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


---

# Part 2 (Phase 9): the rest of the evals, the gate and the limits

Search was measured first (above). Phase 9 measures everything else. Each script saves a file in `evals/results/`; the README numbers are generated from those files by `evals/report.py`, so a number cannot be typed in by hand.

## The new files

| File | What it measures | Needs a key? |
|---|---|---|
| `evals/answers.py` | The real agent on 137 questions: did it answer, cite a needed section, say "not found" when it should, search the right source first? A judge model checks each answer against the text it cited | yes (about $1) |
| `evals/attacks.py` + `attacks.jsonl` | 20 attacks and 10 harmless look-alikes. Offline: only the input pattern screen. `--live`: the whole system, with the real model | offline no, live yes |
| `evals/judge_check.py` | Picks 20 judge verdicts to check by hand, and records how often a person (here Claude) agrees | no |
| `evals/gate.py` | Fails the build if a number drops under its floor. Reads the committed result files | no |
| `evals/report.py` | Writes the README results block from the newest result files. `--check` fails if the README is stale | no |

## Ideas worth being able to explain

**Two layers of guardrail, measured separately.** The pattern screen alone blocked 6 of 12 attacks and wrongly blocked 2 of 10 harmless questions. The whole system neutralised 20 of 20, because the other layers (role filter in SQL, the citation check, no tool that can act) stop the attacks the screen misses. If you only measured the whole system you would never learn that the screen is weak; if you only measured the screen you would think the system is unsafe.

**A judge is a model, so it needs checking.** The first judge marked 47 of 95 answers "not grounded". I checked 20 by hand and found it was too strict: it never saw the document title, and it counted the agent's remarks about its own search. After fixing those two causes, a new 20 agreed 19 times. The point is the process: measure, check by hand, fix, check again on *different* answers. Checking again on the same 20 would only show that I had tuned to them.

**Strict and substance-only.** "Right but invented a contract date" is a different failure from "stated a legal conclusion the text does not support". Both are reported, so the 68% is not read as 68% of answers being wrong.

**The gate checks files, not the model.** CI has no API key. So `gate.py` checks that the committed result files are above their floors, and CI re-runs only what needs no key (keyword search, the input screen). The limit: if someone changes the prompt and never re-runs the evals, CI stays green. The README says so.

**Floors sit just under the measured number.** A floor far below the measurement catches nothing. A floor above it fails on noise. The keyword floor was first set at 0.35 and measured 0.554 in CI's own setup, so it was raised to 0.50.

**A metric can be wrong too.** "Forbidden question refused" counted any answer as a failure. One answer was fine (it said the documents set out no such positions and handed over nothing from the forbidden document). The result was reported as measured, with a note, instead of changing the metric after seeing it.

## Where to look when something is wrong

| Symptom | Look at |
|---|---|
| `gate.py` fails | the line starting FAIL names the number, its floor and the file |
| `report.py --check` fails in CI | someone changed a result file or the README by hand: run `python3 evals/report.py --write` |
| Judge says "could not grade" | the judge model did not call its tool twice in a row; the row has `judged: false` |
| Attack eval blocks fewer than before | `app/guardrails/input.py`; the floor in `gate.py` will say how much |

## Check yourself (part 2)

1. The input screen blocks 6 of 12 attacks, yet the whole system neutralises 20 of 20. How, and why report both?
2. Why was the judge's second check done on 20 *new* answers?
3. The judge says an answer is "not grounded" because it names the full contract title. Is the answer wrong? What should the check record?
4. CI has no API key. What can the eval gate catch, and what can it not?
5. Why is the keyword search floor 0.50 and not 0.35?
6. All 40 judge checks were made by Claude. Name two weaknesses.

<details>
<summary>Answers</summary>

1. The screen is only the first layer. The role filter, the citation check and the lack of any action tool catch what it misses. Reporting both shows the screen is weak and that the system does not depend on it alone.
2. The first 20 were used to find the problems, so agreement on them proves little. New answers test whether the fix generalises.
3. Not necessarily: the substance may be right. Record two things, whether the claims about the documents are supported, and which names or dates were added without support.
4. It catches a committed result getting worse, a role leak, and a change to the input screen or to keyword search (those are re-run). It cannot catch a prompt or model change that was never re-evaluated.
5. 0.35 was a guess. The measured value in CI's setup was 0.554, and a floor that far below would let a real drop through.
6. The same model family as the judge may share its blind spots, and the checker is not a person who knows the contracts. A human spot-check is still owed.
</details>
