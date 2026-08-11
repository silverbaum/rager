"""Render agent replies (markdown) to sanitized HTML for the chat UI.

Model output is untrusted input: it can echo text from ingested documents, which
may itself contain HTML or scripts. Markdown is rendered with raw HTML disabled
and the result is then run through bleach, so neither the model nor a poisoned
document can inject markup into the page.
"""

import re
from html import escape as _escape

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

# Pulled out of the markdown source before it hits markdown-it, so LaTeX's own
# `_`/`*`/`#`/`\` don't get parsed as markdown syntax. Block forms ($$...$$,
# \[...\]) are matched before inline so they don't get shadowed. $-delimited
# forms are non-greedy and forbid an embedded '$' so "$5 and $10" doesn't get
# swallowed as one span — real LaTeX has no reason to contain a literal
# dollar sign. \(...\)/\[...\] are unambiguous and preferred (see system
# prompt) since they don't collide with currency.
_MATH_BLOCK = re.compile(r"\$\$([^$]+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
_MATH_INLINE = re.compile(r"\$([^\s$][^$]*?)\$|\\\((.+?)\\\)", re.DOTALL)
# Bleach's HTML5 tokenizer strips NUL bytes and normalizes some whitespace,
# so the placeholder has to survive plain HTML (de)serialization intact —
# alphanumeric with a low-entropy fixed prefix/suffix, unlikely to collide
# with real model output.
_MATH_PLACEHOLDER = "MATHPLACEHOLDER{}ENDMATHPLACEHOLDER"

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

# KaTeX auto-render (loaded client-side) scans for these delimiters and
# typesets in place; the raw LaTeX source is the element's text content, so
# bleach sees plain text and there's nothing for it to strip.
_MATH_DELIMS = {"block": ("\\[", "\\]"), "inline": ("\\(", "\\)")}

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


# Fenced (```) or inline (`) code — split out first so a literal '$' in a
# code sample (shell prompts, etc.) is never mistaken for math.
_CODE_SPAN = re.compile(r"```.*?```|``.*?``|`[^`]*`", re.DOTALL)


def _extract_math(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace $$...$$ / $...$ spans with placeholders before markdown parsing.

    Returns the placeholder-laden text plus the list of (kind, latex) pairs,
    indexed by placeholder position, so they can be spliced back in as plain
    text after markdown-it and bleach have both run.
    """
    stash: list[tuple[str, str]] = []

    def stow(kind: str) -> "re.Match[str] -> str":
        def repl(m: "re.Match[str]") -> str:
            latex = next(g for g in m.groups() if g is not None)
            stash.append((kind, latex.strip()))
            return _MATH_PLACEHOLDER.format(len(stash) - 1)

        return repl

    # Only substitute in the segments between code spans, so '$' inside code
    # (e.g. `$PATH` or `echo $x`) is left alone.
    pieces = _CODE_SPAN.split(text)
    code_spans = _CODE_SPAN.findall(text)
    for i, piece in enumerate(pieces):
        piece = _MATH_BLOCK.sub(stow("block"), piece)
        piece = _MATH_INLINE.sub(stow("inline"), piece)
        pieces[i] = piece

    out = []
    for i, piece in enumerate(pieces):
        out.append(piece)
        if i < len(code_spans):
            out.append(code_spans[i])
    return "".join(out), stash


_PLACEHOLDER_RE = re.compile(r"MATHPLACEHOLDER(\d+)ENDMATHPLACEHOLDER")


def _restore_math(html: str, stash: list[tuple[str, str]]) -> str:
    """Splice the stashed LaTeX back in as KaTeX auto-render delimiters."""

    def repl(m: "re.Match[str]") -> str:
        kind, latex = stash[int(m.group(1))]
        open_delim, close_delim = _MATH_DELIMS[kind]
        css_class = "math-block" if kind == "block" else "math-inline"
        return f'<span class="{css_class}">{open_delim}{_escape(latex)}{close_delim}</span>'

    return _PLACEHOLDER_RE.sub(repl, html)


def render_markdown(text: str) -> Markup:
    """Render markdown to sanitized HTML, safe to drop into the page."""
    if not text:
        return Markup("")

    text, math_stash = _extract_math(text)
    html = _md.render(text)
    html = bleach.clean(
        html,
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        protocols=ALLOWED_PROTOCOLS,
        strip=True,
    )
    html = _wrap_citations(html)
    html = _restore_math(html, math_stash)
    # Links go to third-party sources; don't leak the opener.
    html = html.replace("<a ", '<a target="_blank" rel="noopener noreferrer" ')
    return Markup(html)
