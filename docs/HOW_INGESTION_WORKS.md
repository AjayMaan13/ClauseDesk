# How ingestion works (Phases 1 and 2)

Ingestion turns files into rows in Postgres that search can use later. This page follows one file, `data/policies/purchasing-approval-policy.md`, from disk to database.

Run it yourself (the first run embeds, the second finds nothing to do):

```bash
cd api && uv run --env-file ../.env python -m app.ingest ../data/policies
```

## The picture

```
file on disk
   │  parse.py        read it, check the metadata (who may read it?)
   ▼
ParsedDocument        title, allowed_roles, pages of text
   │  chunk.py        cut the text into pieces of about 1,500 characters
   ▼
Chunks                "Purpose" (202 chars), "Approval thresholds" (450 chars) ...
   │  embeddings.py   turn each chunk into 1,536 numbers (cached)
   ▼
vectors
   │  pipeline.py     save document + chunks + vectors in one transaction
   ▼
Postgres: documents, chunks
```

## Step by step

**1. `parse.py`: read the file and check who may see it.**
The top of the file holds metadata between two `---` lines:

```
title: Purchasing Approval Policy
allowed_roles: [procurement, hr, legal]
```

If `allowed_roles` is missing or misspelled, the file is **rejected**. A typo here must never quietly change who can read a document. If the file was stored before and is now broken, the old copy is **deleted** too, because it may have been visible to more people than the file now says.

**2. `chunk.py`: cut it into pieces.**
Search returns chunks, not whole files, so a chunk should be about one thing. The rules:
- A heading (`## Approval thresholds`) starts a new chunk. The heading text becomes the chunk's `section`, which citations show later.
- Short paragraphs are packed together up to 1,500 characters. A longer paragraph is cut at a line end, then a sentence end, then a space.
- A chunk never crosses a page, so every citation has one page number.

This file becomes 6 chunks. The first is the "Purpose" paragraph.

**3. `embeddings.py`: turn text into numbers.**
An embedding is a list of 1,536 numbers that stands for the meaning of a text. Texts with similar meaning get similar numbers, which is what vector search uses.
Each embedding costs an API call, so `CachedEmbedder` checks the `embedding_cache` table first (key: model + hash of the text) and asks OpenRouter only for what is missing. The title and section are added in front of each chunk's text before embedding, so a very short chunk still carries its context.

**4. `pipeline.py`: save it.**
Before anything is embedded, the pipeline computes a **fingerprint**: a hash of the chunking version, the embedding model, the metadata and the text. If the stored fingerprint matches, the file is skipped. That is why the second run says `API calls: 0`. Change one word in a file and only that file is ingested again. Change the embedding model and every file is, because old vectors from another model would be useless.
Saving happens in one transaction: delete the old copy, insert the document, insert its chunks. If anything fails half way, nothing changes.

## Where to look when something is wrong

| Symptom | Look at |
|---|---|
| "no front matter" or "bad metadata" | `parse.py`, the file's top lines |
| Chunks too long or too short | `MAX_CHARS` and the heading patterns in `chunk.py` |
| Everything is re-embedded every run | `fingerprint()` in `pipeline.py`, or autocommit in `CachedEmbedder` |
| A document someone should not see appears | `allowed_roles` in the file, then the search SQL (Phase 3) |

## Check yourself (answer in your own words, no peeking)

1. Why is a file with a missing `allowed_roles` rejected instead of getting a default?
2. Why does the fingerprint include the embedding model?
3. What would happen if the database insert were not in a transaction?
4. Why is the embedding done *before* the transaction starts?
5. You change `MAX_CHARS` to 800. What must you also change, and why?

<details>
<summary>Answers</summary>

1. A default would silently decide who can read the file. Failing loudly is safer.
2. Vectors from different models are not comparable. A new model means every chunk needs a new vector.
3. A crash between the delete and the inserts would leave a document with no chunks, or a mix of old and new.
4. Embedding is a slow network call. Holding a transaction open during it would block other work for no reason.
5. `VERSION` in `chunk.py`. It is part of the fingerprint, so bumping it makes every file ingest again with the new size.
</details>
