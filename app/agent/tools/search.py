import os
from functools import lru_cache

from openai import OpenAI
from pgvector import Vector
from pydantic import BaseModel, Field

IS_OPENROUTER = os.getenv("OPENROUTER_API_KEY") is not None


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY", os.getenv("OPENAI_API_KEY")),
        base_url="https://openrouter.ai/api/v1"
        if os.getenv("OPENROUTER_API_KEY")
        else "https://api.openai.com/v1/responses",
    )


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


class SearchResultsRelevance(BaseModel):
    relevant: bool = Field(
        ..., description="Are the search results relevant to the query"
    )


class QueryRewriterOutput(BaseModel):
    rewritten_query: str = Field(
        ..., description="The rewritten query to improve search relevance"
    )


def check_result_relevance(search_results, query: str) -> SearchResultsRelevance | None:
    """Check if the search results are relevant to the query."""
    res = get_client().responses.parse(
        model="inclusionai/ling-2.6-flash" if IS_OPENROUTER else "gpt-5.6-luna",
        instructions="You are an agent that evaluates the relevance of search results to a given query.",
        text_format=SearchResultsRelevance,
        input=[
            {
                "role": "user",
                "content": f"Evaluate the following search results for the query: '{query}'.\n\n--  Search Results --\n{search_results}\n\nAre these search results relevant to the query?",
            }
        ],
    )
    return res.output_parsed


def rewrite_query(query) -> str | None:
    rewriter = get_client().responses.parse(
        model="openai/gpt-oss-120b" if IS_OPENROUTER else "gpt-5.6-luna",
        instructions="""You are an agent that rewrites search queries to improve search relevance.
        Given a query, you should rewrite it to be more specific and clear, while maintaining the original intent.
        Avoid changing the meaning of the query. Expand abbreviations and clarify jargon or ambiguous terms.
        The rewritten query should reflect the user's intent more accurately and be suitable for use in a search query into a vector database.""",
        input=f"Rewrite the following query to improve search relevance: '{query}'.",
        text_format=QueryRewriterOutput,
    )
    if rewriter.output_parsed:
        return rewriter.output_parsed.rewritten_query
    else:
        return None


def search(conn, query: str, limit: int = 4, force: bool = False) -> list[dict]:
    """Hybrid (dense + keyword) search over the documents table, combined via reciprocal rank fusion."""
    embedding = (
        get_client()
        .embeddings.create(model="text-embedding-3-small", input=query)
        .data[0]
        .embedding
    )
<<<<<<< HEAD
    k = 60
    rows = conn.execute(
        SQL, {"query": query, "embedding": Vector(embedding), "k": k, "limit": limit}
    ).fetchall()
    return [{"id": row[0], "content": row[1], "score": float(row[2])} for row in rows]
=======
    k = 50
    rows = conn.execute(
        SQL, {"query": query, "embedding": Vector(embedding), "k": k, "limit": limit}
    ).fetchall()
    results = [
        {"id": row[0], "content": row[1], "score": float(row[2])} for row in rows
    ]
    # rel_check = check_result_relevance([result["content"] for result in results], query)
    if (
        not force and results[0]["score"] < 0.1
    ):  # If the top result has a low score, rewrite the query and search again
        new_query = rewrite_query(query)
        if new_query:
            return search(conn, new_query, limit, True)
    return results
>>>>>>> rewriter
