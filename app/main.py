from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv
from markupsafe import Markup
import json

from app.agent.agent import run_agent_stream
from app.render import render_markdown

load_dotenv()

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat")
def chat(message: str = Form(...), history: str = Form("[]")):
    parsed_history = json.loads(history)

    def event_stream():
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
                yield _sse("done", {
                    "html": html,
                    "history": json.dumps(event["history"]),
                })
            else:
                yield _sse(event["type"], {"text": event["text"]})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
