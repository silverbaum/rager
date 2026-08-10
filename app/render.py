"""Render agent replies (markdown) to sanitized HTML for the chat UI.

Model output is untrusted input: it can echo text from ingested documents, which
may itself contain HTML or scripts. Markdown is rendered with raw HTML disabled
and the result is then run through bleach, so neither the model nor a poisoned
document can inject markup into the page.
"""

import re

import bleach
from markdown_it import MarkdownIt
from markupsafe import Markup

# `html=False` drops raw HTML in the markdown source rather than passing it
# through — the first half of the defence, before bleach.
# `breaks` stays off: models hard-wrap prose, and turning every newline into a
# <br> would break mid-sentence. Blank lines still start new paragraphs.
_md = MarkdownIt("commonmark", {"html": False, "linkify": True, "breaks": False})
_md.enable("table")
_md.enable("strikethrough")

ALLOWED_TAGS = [
    "p",
    "br",
    "hr",
    "strong",
    "em",
    "del",
    "code",
    "pre",
    "ul",
    "ol",
    "li",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
    "a",
    "span",
]

ALLOWED_ATTRIBUTES = {
    "a": ["href", "title", "rel", "target"],
    "span": ["class"],
    "th": ["align"],
    "td": ["align"],
}

# No javascript:/data: — only ordinary web links survive.
ALLOWED_PROTOCOLS = ["http", "https", "mailto"]

# Citation markers the system prompt asks for: [1] or [1, 13].
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _wrap_citations(html: str) -> str:
    """Wrap [1, 13] citation markers in a span so they can be styled.

    Runs after sanitizing, and only ever inserts a fixed span with a static
    class, so it cannot reintroduce markup. Skips anything inside a tag, or
    inside code/pre where brackets are literal.
    """
    parts = re.split(r"(<[^>]+>)", html)
    out = []
    depth = 0
    for part in parts:
        if part.startswith("<"):
            tag = part.lower()
            if tag.startswith(("<code", "<pre")):
                depth += 1
            elif tag.startswith(("</code", "</pre")):
                depth = max(0, depth - 1)
            out.append(part)
        elif depth:
            out.append(part)
        else:
            out.append(_CITATION.sub(r'<span class="citation">[\1]</span>', part))
    return "".join(out)


def render_markdown(text: str) -> Markup:
    """Render markdown to sanitized HTML, safe to drop into the page."""
    if not text:
        return Markup("")

    html = _md.render(text)
    html = bleach.clean(
        html,
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        protocols=ALLOWED_PROTOCOLS,
        strip=True,
    )
    html = _wrap_citations(html)
    # Links go to third-party sources; don't leak the opener.
    html = html.replace("<a ", '<a target="_blank" rel="noopener noreferrer" ')
    return Markup(html)
