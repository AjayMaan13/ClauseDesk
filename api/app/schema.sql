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
