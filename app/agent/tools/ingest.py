import io
import os
from functools import lru_cache

import psycopg
import pypdf
import tiktoken
from openai import OpenAI
from pgvector import Vector
from pgvector.psycopg import register_vector

EMBEDDING_MODEL = "text-embedding-3-small"
MAX_CHUNK_TOKENS = 8192  # stay under the model's 8192-token input limit
CHUNK_OVERLAP_TOKENS = (
    200  # avoid losing context for passages that straddle a chunk boundary
)
<<<<<<< HEAD
EMBEDDING_BATCH_SIZE = 100  # keep well under the API's per-request item limit
=======
EMBEDDING_BATCH_SIZE = 80  # keep well under the API's per-request item limit
SMALL_MODEL_MAX_REQUEST_TOKENS = 300000
>>>>>>> rewriter


@lru_cache
def get_client() -> OpenAI:
    return OpenAI()


def chunk_text(
    text: str, max_tokens: int = MAX_CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP_TOKENS
) -> list[str]:
    """Split text into chunks that fit within the embedding model's token limit."""
    encoding = tiktoken.encoding_for_model(EMBEDDING_MODEL)
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    chunks = []
    step = max_tokens - overlap
    for start in range(0, len(tokens), step):
        chunks.append(encoding.decode(tokens[start : start + max_tokens]))
        if start + max_tokens >= len(tokens):
            break
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    client = get_client()
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[i : i + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend(item.embedding for item in response.data)
    return embeddings


def connect() -> psycopg.Connection:
    # DATABASE_URL is authoritative for the DB name. On Railway, DATABASE_URL is
    # injected by the Postgres plugin and DATABASE_NAME is unset — forcing a
    # default here would override the URL's dbname and fail to connect. psycopg
    # treats `dbname=None` as "use the conninfo value".
    conninfo = os.getenv("DATABASE_URL", "host=localhost user=rager password=demorager")
    dbname = os.getenv("DATABASE_NAME")
    return psycopg.connect(conninfo=conninfo, dbname=dbname or None, autocommit=True)


def get_connection() -> psycopg.Connection:
    """Connect and register the pgvector adapter. Requires the `vector` extension to
    already exist (see init_vector_db) — use connect() + init_vector_db() on first setup."""
    conn = connect()
    register_vector(conn)
    return conn


def init_vector_db(conn: psycopg.Connection):
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS documents (id bigserial PRIMARY KEY, name text NOT NULL, content text, embedding vector(1536), created_at timestamptz NOT NULL DEFAULT now())"
    )
    # Backfill the column on pre-existing tables (first-run or older installs).
    conn.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now()"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS documents_content_gin ON documents USING GIN (to_tsvector('english', content))"
    )
    register_vector(conn)


def ingest(conn: psycopg.Connection, documents: list[dict]):
    # documents = [{"name": docname, "content": content}, ...]
    doc_chunks = [
        {"name": document["name"], "chunks": chunk}
        for document in documents
        for chunk in chunk_text(document["content"])
        if chunk.strip()
    ]
    vectors = embed([chunk["chunks"] for chunk in doc_chunks])
    for content, vector in zip(doc_chunks, vectors):
        conn.execute(
            "INSERT INTO documents (name, content, embedding) VALUES (%s, %s, %s)",
            (content["name"], content["chunks"], Vector(vector)),
        )


def read_documents(document_paths: list[str], is_pdf: bool) -> list[dict[str, str]]:
    documents = []
    if is_pdf:
        for path in document_paths:
            with open(path, "rb") as f:
                pdf_reader = pypdf.PdfReader(f)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text()
                documents.append({"name": os.path.basename(path), "content": text})
    else:
        for path in document_paths:
            with open(path, "r") as f:
                documents.append({"name": os.path.basename(path), "content": f.read()})
    return documents


def extract_document(name: str, data: bytes) -> str:
    """Extract searchable text from an uploaded file's bytes (PDF or plain text).

    Mirrors ``read_documents`` but operates on raw bytes (the upload route has no
    on-disk file to read). PDFs are parsed with pypdf; everything else is read as
    UTF-8 text. Chunking + embedding happen later in ``ingest``.
    """
    if name.lower().endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="replace")


def main():
    import argparse

    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Ingest documents into the vector database."
    )
    parser.add_argument("documents", help="List of documents to ingest", nargs="+")
    parser.add_argument("--pdf", help="flag the documents as PDF", action="store_true")

    args = parser.parse_args()
    parsed_docs = read_documents(args.documents, args.pdf)

    conn = connect()
    init_vector_db(conn)
    ingest(conn, parsed_docs)
    conn.close()


if __name__ == "__main__":
    main()
