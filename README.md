# rager
This repo is me experimenting to learn a bit more about RAG.

It is just a web app / chatbot running on FastAPI connected to a pgvector database.
It has a chatbot and a document upload form. Uploads are converted to text chunks, which are stored with their vector embeddings in Postgres.
The agent has a hybrid search tool that combines semantic (dense/vector) search and lexical (sparse/keyword) search in pgvector using equal-weight Reciprocal Rank Fusion.

I also added some financial tools for fun, including FF3 factor regression (based only on the US research factors from Ken French's database)

## Architecture

### Backend

- [`app/main.py`](app/main.py) defines the FastAPI routes and streams chat replies over Server-Sent Events.
- [`app/agent/agent.py`](app/agent/agent.py) runs the streaming agent loop through the Responses API and defines document search, compound interest, and factor plot tools.
- [`app/agent/tools/search.py`](app/agent/tools/search.py) combines pgvector cosine-distance rankings and PostgreSQL full-text rankings using equal-weight Reciprocal Rank Fusion. If the top result scores below the threshold, it can rewrite the query and retry once.
- [`app/agent/tools/ingest.py`](app/agent/tools/ingest.py) powers both uploads and the `rager-ingest` CLI. It extracts text from PDFs or plain-text files, splits it into overlapping chunks, and stores each chunk with its source filename and dense embedding. PostgreSQL indexes the chunk text for keyword search.
- [`app/agent/tools/finance.py`](app/agent/tools/finance.py) calculates compound interest and runs Fama–French three-factor regressions to generate exposure charts.
- [`app/render.py`](app/render.py) converts the final Markdown reply to sanitized HTML and preserves LaTeX for browser-side rendering.

### Frontend

- [`templates/index.html`](templates/index.html) defines the chat page. JS submits the chat "form" with `fetch`, displays streamed tokens as plain text, and replaces them with the final server-rendered HTML. KaTeX renders any math.
- [`templates/docs.html`](templates/docs.html) lists ingested documents by filename and shows an upload form when `UPLOAD_PASSWORD` is set.

### Resources

- [Hybrid Search with RRF — Chroma Docs](https://docs.trychroma.com/cloud/search-api/hybrid-search)
- [Agentic RAG — Hugging Face smolagents](https://huggingface.co/docs/smolagents/examples/rag)
- [How to Build LLM Applications with pgvector — Tiger Data](https://www.tigerdata.com/blog/how-to-build-llm-applications-with-pgvector-vector-store-in-langchain)
