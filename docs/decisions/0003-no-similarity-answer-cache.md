# 3. Exact-match answer cache, not a similarity cache

**Status:** accepted (Phase 8)

## Context

A repeated question should not cost another model run. A common idea is to reuse an old answer when the new question is "close enough" by embedding distance.

## Decision

Cache an answer only for the **same** question after trimming, lower-casing and collapsing spaces, and only when the role, corpus version, prompt version and model are also the same (`app/cache/answers.py`). Only answers that passed the output check are stored.

## Why

"Contracts over $10k need a director" and "contracts under $10k need a director" are almost identical to an embedding and have opposite answers. A wrong cached answer is worse than a slow right one, and a wrong answer served to many people is worse still. Exact matching can miss a repeat ("what's the limit" against "what is the limit"), but it cannot serve an answer to the wrong question.

## What each part of the key prevents

| Part | Prevents |
|---|---|
| role | one role being shown what only another may read |
| corpus version (documents that role can read) | an answer outliving the document it came from |
| prompt version, model | a better prompt or model never being used for questions already cached |

## Measured

Six repeated questions: 12 model calls, $0.00333 and 20 s the first time; 0 calls, $0 and 0.02 s the second (`evals/results/2026-12-11-210446-caching.json`). That is the best case, because every question was repeated. The real hit rate depends on how often people repeat themselves; the table counts `hits` so it can be measured.

## What would change this

If the logs showed many near-duplicate questions that miss, the next step would be a **question-rewriting** step that normalises wording (still exact-matching the result), not a distance threshold.
