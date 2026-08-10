from functools import lru_cache

from openai import OpenAI
from pgvector import Vector


@lru_cache
def get_client() -> OpenAI:
    return OpenAI()


SQL = """
WITH semantic_search AS (
    SELECT id, RANK () OVER (ORDER BY embedding <=> %(embedding)s) AS rank
    FROM documents
    ORDER BY embedding <=> %(embedding)s
    LIMIT 20
),
keyword_search AS (
    SELECT id, RANK () OVER (ORDER BY ts_rank_cd(to_tsvector('english', content), query) DESC)
    FROM documents, plainto_tsquery('english', %(query)s) query
    WHERE to_tsvector('english', content) @@ query
    ORDER BY ts_rank_cd(to_tsvector('english', content), query) DESC
    LIMIT 20
)
SELECT
    documents.id,
    documents.content,
    COALESCE(1.0 / (%(k)s + semantic_search.rank), 0.0) +
    COALESCE(1.0 / (%(k)s + keyword_search.rank), 0.0) AS score
FROM semantic_search
FULL OUTER JOIN keyword_search ON semantic_search.id = keyword_search.id
JOIN documents ON documents.id = COALESCE(semantic_search.id, keyword_search.id)
ORDER BY score DESC
LIMIT %(limit)s
"""


def search(conn, query: str, limit: int = 5) -> list[dict]:
    """Hybrid (dense + keyword) search over the documents table, combined via reciprocal rank fusion."""
    embedding = (
        get_client()
        .embeddings.create(model="text-embedding-3-small", input=query)
        .data[0]
        .embedding
    )
    k = 60
    rows = conn.execute(
        SQL, {"query": query, "embedding": Vector(embedding), "k": k, "limit": limit}
    ).fetchall()
    return [{"id": row[0], "content": row[1], "score": float(row[2])} for row in rows]
