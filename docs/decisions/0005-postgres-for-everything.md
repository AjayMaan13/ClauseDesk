# 5. Postgres for everything

**Status:** accepted (Phases 1 to 9)

## Context

The app needs: documents and chunks with vectors, keyword search, an embedding cache, an answer cache, saved state for paused reviews, reviews and approvals, an audit trail, batch job bookkeeping, and a spend log.

## Decision

Use one Postgres database (with the `pgvector` extension) for all of it: `chunks.embedding` with an HNSW index and a generated `tsvector` column for keyword search; ordinary tables for both caches, the audit trail, batch jobs and the spend log; and LangGraph's Postgres checkpointer for paused reviews.

## Why

One service to run, back up, secure and deploy. Role filtering is a SQL `WHERE` clause in the same query as the search, so there is no second system whose permissions could drift. A review's checkpoint and its approval row can be written in one transaction.

## Consequences

- No Redis, no separate vector database. The caches are slower than an in-memory store but were never the bottleneck: the model call is.
- The login-attempt counter is the one thing held in memory (`app/limits.py`), so it resets on restart and is per process.
- The 10,015-chunk eval corpus is small. Nothing here was tested at a scale where HNSW build time or index memory would matter.

## What would change this

Many replicas (the in-memory login limit and `fail_interrupted` both assume one process), or a corpus in the millions of chunks, would justify a separate store for the vectors or a queue for background work.
