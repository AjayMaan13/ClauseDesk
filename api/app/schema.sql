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

-- Caching and batch (Phase 8) -------------------------------------------------

-- Verified answers to questions, so a repeated question costs nothing.
-- The key is a hash of: question + role + corpus version + prompt version + model.
CREATE TABLE IF NOT EXISTS answer_cache (
  key            text PRIMARY KEY,
  role           text NOT NULL,
  corpus_version text NOT NULL,
  prompt_version text NOT NULL,
  model          text NOT NULL,
  answer         text NOT NULL,
  citations      bigint[] NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now(),
  hits           int NOT NULL DEFAULT 0      -- how often it was served
);

-- One row per bulk review request sent to OpenRouter's batch service.
CREATE TABLE IF NOT EXISTS batch_jobs (
  id             bigserial PRIMARY KEY,
  openrouter_id  text UNIQUE,       -- NULL until the batch has been sent
  status         text NOT NULL DEFAULT 'preparing'
                 CHECK (status IN ('preparing', 'submitted', 'finishing', 'finished', 'failed')),
  role           text NOT NULL,     -- the role that started it: its searches only see what it may read
  created_by     text NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now(),
  finished_at    timestamptz,
  model          text NOT NULL,
  prompt_version text NOT NULL,
  review_ids     bigint[] NOT NULL DEFAULT '{}',  -- the reviews this batch carries
  error          text
);

-- One row per model question in a batch: "what does this contract say about rule X?"
CREATE TABLE IF NOT EXISTS batch_requests (
  id           bigserial PRIMARY KEY,
  batch_job_id bigint NOT NULL REFERENCES batch_jobs ON DELETE CASCADE,
  custom_id    text NOT NULL,       -- "review-7-CT-04": comes back with the answer
  review_id    bigint NOT NULL REFERENCES reviews ON DELETE CASCADE,
  rule_id      text NOT NULL,
  excerpts     jsonb NOT NULL,      -- the contract text the model was shown
  status       text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'failed')),
  report       jsonb,               -- the checked answer, once it arrives
  cost         numeric,
  error        text,
  retried      boolean NOT NULL DEFAULT false,  -- asked again, one request, after it failed
  UNIQUE (batch_job_id, custom_id)
);

-- Spend limit (Phase 9) -------------------------------------------------------

-- Every model call that costs money adds a line, so a public demo can be capped.
CREATE TABLE IF NOT EXISTS usage_log (
  id       bigserial PRIMARY KEY,
  at       timestamptz NOT NULL DEFAULT now(),
  user_id  text NOT NULL,
  kind     text NOT NULL,          -- 'ask' or 'review'
  cost_usd numeric NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_log_at ON usage_log (at);
