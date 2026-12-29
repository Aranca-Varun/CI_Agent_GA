CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE vector_embeddings
    ADD COLUMN IF NOT EXISTS embedding vector(384);

ALTER TABLE vector_embeddings
    ALTER COLUMN dimensions SET DEFAULT 384;

COMMENT ON COLUMN vector_embeddings.embedding IS
    '384-dimensional sentence-transformer embedding for pgvector cosine search';

CREATE INDEX IF NOT EXISTS idx_vector_embeddings_cosine
    ON vector_embeddings
    USING hnsw (embedding vector_cosine_ops);
