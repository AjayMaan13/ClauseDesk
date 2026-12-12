CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
  id            bigserial PRIMARY KEY,
  source_path   text UNIQUE NOT NULL,
  title         text NOT NULL,
  doc_type      text NOT NULL,
  department    text NOT NULL,
  allowed_roles text[] NOT NULL CHECK (cardinality(allowed_roles) > 0),
  content_hash  text NOT NULL,
  is_synthetic  boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS chunks (
  id          bigserial PRIMARY KEY,
  document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
  ordinal     int NOT NULL,
  section     text,
  page        int,
  content     text NOT NULL,
  embedding   vector(1536) NOT NULL,
  tsv         tsvector GENERATED ALWAYS AS
              (to_tsvector('english', coalesce(section, '') || ' ' || content)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_vec ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS embedding_cache (
  model     text NOT NULL,
  text_hash text NOT NULL,
  embedding vector(1536) NOT NULL,
  PRIMARY KEY (model, text_hash)
);

-- Contract review (Phase 7) ---------------------------------------------------

-- One row per review of one uploaded contract.
CREATE TABLE IF NOT EXISTS reviews (
  id             bigserial PRIMARY KEY,
  document_id    bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
  status         text NOT NULL DEFAULT 'processing'
                 CHECK (status IN ('processing', 'awaiting_approval', 'approved', 'rejected', 'failed')),
  draft          text,            -- the drafted reply to the vendor
  model          text,
  prompt_version text,
  created_by     text NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now(),
  error          text             -- why it failed, if it did
);

-- One row per rule per review: what the contract says about that rule.
CREATE TABLE IF NOT EXISTS findings (
  id          bigserial PRIMARY KEY,
  review_id   bigint NOT NULL REFERENCES reviews ON DELETE CASCADE,
  rule_id     text NOT NULL,
  verdict     text NOT NULL CHECK (verdict IN ('ok', 'violation', 'missing', 'unclear')),
  flagged     boolean NOT NULL,   -- does a person need to look at this?
  severity    text NOT NULL,
  chunk_id    bigint REFERENCES chunks ON DELETE CASCADE,  -- the clause; NULL if there is none
  explanation text NOT NULL
);

-- The human decision. UNIQUE(review_id) means a review can be decided only once.
CREATE TABLE IF NOT EXISTS approvals (
  id           bigserial PRIMARY KEY,
  review_id    bigint NOT NULL UNIQUE REFERENCES reviews ON DELETE CASCADE,
  user_id      text NOT NULL,
  decision     text NOT NULL CHECK (decision IN ('approve', 'edit', 'reject')),
  reason       text,
  edited_draft text,
  decided_at   timestamptz NOT NULL DEFAULT now()
);

-- Who did what, and when. Only ever added to.
CREATE TABLE IF NOT EXISTS audit_events (
  id      bigserial PRIMARY KEY,
  at      timestamptz NOT NULL DEFAULT now(),
  user_id text NOT NULL,
  action  text NOT NULL,
  detail  jsonb NOT NULL DEFAULT '{}'
);
