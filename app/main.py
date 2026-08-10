import json
import logging
import os
import secrets

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from app.agent.agent import run_agent_stream
from app.agent.tools.ingest import connect, extract_document, ingest, init_vector_db
from app.render import render_markdown

load_dotenv()

# Railway (and most container hosts) capture stdout/stderr as the log stream —
# there's no file to tail. Without an explicit handler, the root logger has
# none attached and defaults to WARNING, so plain logging.info() calls (e.g.
# in app/agent/agent.py) are silently dropped and even uncaught exceptions
# may not surface. Configure once, here, before anything else logs.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

# FastAPI's default interactive docs live at /docs, but this app owns /docs for
# its document-management page — disable the generated Swagger/ReDoc UIs.
app = FastAPI(docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Uploads are gated by UPLOAD_PASSWORD: if it's unset, the deploy has no way to
# verify the caller, so uploading is disabled (the store stays read-only).
UPLOAD_PASSWORD = os.getenv("UPLOAD_PASSWORD")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # keep the app from buffering unbounded uploads


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat")
def chat(message: str = Form(...), history: str = Form("[]")):
    parsed_history = json.loads(history)

    def event_stream():
        try:
            for event in run_agent_stream(message, parsed_history):
                if event["type"] == "done":
                    # `history` carries the raw markdown reply (what the model
                    # should see next turn); `html` is the sanitized render for
                    # display, swapped in once streaming finishes. Charts are
                    # generated server-side (not authored by the model), so they
                    # bypass the markdown sanitizer and are appended directly.
                    html = render_markdown(event["reply"])
                    for image in event.get("images", []):
                        html += Markup(
                            '<img class="chart" src="data:image/png;base64,{}" '
                            'alt="Factor exposure chart for {}">'
                        ).format(image["data"], image["ticker"])
                    yield _sse(
                        "done",
                        {
                            "html": html,
                            "history": json.dumps(event["history"]),
                        },
                    )
                else:
                    yield _sse(event["type"], {"text": event["text"]})
        except Exception:
            # Without this, an exception raised mid-generator (bad DB
            # connection, OpenAI API error, etc.) just kills the SSE stream:
            # the client sees it end without a "done" event and shows a
            # generic error, while the server logs nothing at all. Log the
            # full traceback and tell the client explicitly so the stream
            # ends deterministically instead of just going silent.
            logger.exception("POST /chat failed for message=%r", message)
            yield _sse("error", {"text": "Something went wrong. Try again."})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/docs", response_class=HTMLResponse)
def docs_page(request: Request):
    documents = []
    try:
        # Lazy bootstrap: a fresh deployment has no table until the first visit.
        # Idempotent (CREATE ... IF NOT EXISTS), so safe to run on every load.
        conn = connect()
        init_vector_db(conn)
        rows = conn.execute(
            """
            SELECT name,
                   count(*)            AS chunks,
                   sum(length(content)) AS size,
                   max(created_at)     AS created_at
            FROM documents
            GROUP BY name
            ORDER BY coalesce(max(created_at), '1900-01-01') DESC, name
            """
        ).fetchall()
        documents = [
            {"name": r[0], "chunks": r[1], "size": r[2] or 0, "created_at": r[3]}
            for r in rows
        ]
        conn.close()
    except Exception:
        # DB unreachable: still render the page (an empty store); upload will
        # surface the real error.
        logger.exception("GET /docs failed to load documents")

    return templates.TemplateResponse(
        request,
        "docs.html",
        {
            "documents": documents,
            "ok": request.query_params.get("ok"),
            "err": request.query_params.get("err"),
            "uploads_enabled": UPLOAD_PASSWORD is not None,
        },
    )


@app.post("/docs/upload")
async def upload_docs(
    password: str = Form(...),
    files: list[UploadFile] = File(...),
):
    if UPLOAD_PASSWORD is None:
        return RedirectResponse("/docs?err=disabled", status_code=303)
    if not secrets.compare_digest(password, UPLOAD_PASSWORD):
        return RedirectResponse("/docs?err=bad-password", status_code=303)

    documents = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            return RedirectResponse("/docs?err=too-large", status_code=303)
        name = os.path.basename(f.filename or "upload")
        if not name:
            continue
        documents.append({"name": name, "content": extract_document(name, data)})

    if not documents:
        return RedirectResponse("/docs?err=empty", status_code=303)

    try:
        conn = connect()
        init_vector_db(conn)
        ingest(conn, documents)
        conn.close()
    except Exception:
        logger.exception("POST /docs/upload ingest failed")
        return RedirectResponse("/docs?err=ingest-failed", status_code=303)

    return RedirectResponse(f"/docs?ok={len(documents)}", status_code=303)
