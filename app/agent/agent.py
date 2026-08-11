import base64
import json
import logging
import os
from collections.abc import Iterator
from functools import lru_cache
from typing import Literal

from openai import OpenAI
from openai.types.responses import ResponseInputParam, ToolParam

from app.agent.tools.finance import calculate_compound_interest
from app.agent.tools.ingest import get_connection
from app.agent.tools.search import search

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

IS_OPENROUTER = os.getenv("OPENROUTER_API_KEY") is not None
MODEL = (
    "openai/gpt-5.6-terra"
    if IS_OPENROUTER
    else os.getenv("OPENAI_MODEL", "gpt-5.6-luna")
)


@lru_cache
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY", os.getenv("OPENAI_API_KEY")),
        base_url="https://openrouter.ai/api/v1"
        if IS_OPENROUTER
        else "https://api.openai.com/v1",
    )


SYSTEM_PROMPT = """You are Finagent, a financial research assistant.
You answer questions mainly related to personal finance and use the search_documents tool to find relevant passages in the ingested document set (filings, studies, reports, transcripts, etc.). Ground your answers in the retrieved passages and cite the document name you drew from using in-text citations and a bibliography at the end. If the documents don't contain the answer, say so instead of guessing.
You are a helpful and accurate assistant. If you don't know the answer, say you don't know. Do not make up answers. If the user asks for your opinion, tell the user that you are an AI and do not have opinions. If the user asks for financial advice, tell the user that you are not a financial advisor and cannot give financial advice.
You have access to financial calculators, such as a compount interest calculator, and a factor regression calculator. If the user asks you to perform a calculation, use the appropriate calculator and show your work. If the user asks you to perform a factor regression analysis on a stock, use only the factor regression calculator for that purpose.
When writing formulas or equations, use LaTeX math: \\(...\\) for inline and $$...$$ on its own line for display equations. Never use a bare single \\$ for a dollar amount (write "USD 25,000" or "25,000 dollars" instead) — it is ambiguous with math delimiters."""

TOOLS: list[ToolParam] = [
    {
        "type": "function",
        "name": "search_documents",
        "description": (
            "Hybrid semantic + keyword search over the ingested document store. "
            "Returns the most relevant passages for a query."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query.",
                },
            },
            "required": ["query"],
        },
        "strict": None,
    },
    {
        "type": "function",
        "name": "calculate_compound_interest",
        "description": "Calculate compound interest given principal, rate, time, and frequency.",
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {
                    "type": "number",
                    "description": "The initial amount of money.",
                },
                "rate": {
                    "type": "number",
                    "description": "The annual interest rate (as a decimal).",
                },
                "time": {
                    "type": "number",
                    "description": "The time the money is invested for, in years.",
                },
                "frequency": {
                    "type": "number",
                    "description": (
                        "The number of times that interest is compounded per year. "
                        "(e.g., 1 for yearly, 4 for quarterly, 12 for monthly, 365 for daily)"
                        " If the user does not specify, assume yearly compounding."
                    ),
                },
            },
            "required": ["principal", "rate", "time", "frequency"],
        },
        "strict": None,
    },
    {
        "type": "function",
        "name": "factor_plot",
        "description": "Generate a plot of FF3 factor exposures for a given stock ticker, date range and time interval.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "The stock ticker symbol.",
                },
                "start_date": {
                    "type": "string",
                    "description": "The start date for the analysis, in YYYY-MM-DD format.",
                },
                "end_date": {
                    "type": "string",
                    "description": "The end date for the analysis, in YYYY-MM-DD format.",
                },
                "interval": {
                    "type": "string",
                    "description": "The interval for the Fama-French factors and stock returns ('daily' or 'weekly').",
                },
            },
            "required": ["ticker", "start_date", "end_date", "interval"],
        },
        "strict": None,
    },
]


def search_documents_tool(conn, query: str) -> str:
    results = search(conn, query)
    return json.dumps(results)


def calculate_compound_interest_tool(
    _conn, principal: float, rate: float, time: float, frequency: float
) -> str:
    result, err = calculate_compound_interest(
        principal=principal,
        rate=rate,
        time=time,
        frequency=int(frequency),
    )
    if err is not None:
        logger.debug(
            f"calculate_compound_interest_tool: principal={principal}, rate={rate}, time={time}, frequency={frequency}, error={err}"
        )
        return json.dumps({"error": str(err)})
    logger.info(
        f"calculate_compound_interest_tool: principal={principal}, rate={rate}, time={time}, frequency={frequency}, result={result}"
    )
    return json.dumps({"result": result})


def factor_plot_tool(
    _conn,
    ticker: str,
    start_date: str,
    end_date: str,
    interval: Literal["daily", "weekly"] = "daily",
) -> str:
    from app.agent.tools.finance import factor_plot

    buf = factor_plot(ticker, start_date, end_date, interval)
    encoded_image = base64.b64encode(buf.getvalue()).decode("utf-8")
    return json.dumps({"ticker": ticker, "image": encoded_image})


TOOL_IMPLEMENTATIONS = {
    "search_documents": search_documents_tool,
    "calculate_compound_interest": calculate_compound_interest_tool,
    "factor_plot": factor_plot_tool,
}


def run_agent_stream(
    message: str, history: list[dict] | None = None, max_steps: int = 5
) -> Iterator[dict]:
    """Run one turn of the agent loop, yielding events as the reply streams.

    Yields `{"type": "token", "text": ...}` for each content delta,
    `{"type": "status", "text": ...}` while a tool call is in flight, and
    exactly one final `{"type": "done", "reply": ..., "history": ..., "images": ...}`.

    `images` (`[{"ticker": ..., "data": <base64 png>}, ...]`) carries any charts
    generated during the turn out-of-band: the model never sees the raw image
    bytes (kept out of `input`/`history` so they aren't replayed — and
    re-billed as input tokens — on every later turn), the caller is
    responsible for embedding them in the displayed reply.

    Uses the Responses API (not Chat Completions): some models (e.g. the
    gpt-5.6 family) reject function tools on /v1/chat/completions entirely.
    `input` items replace `messages`; a `function_call` item (not a
    `tool_calls` list on one assistant message) represents each tool call,
    matched to its `function_call_output` by `call_id`.
    """
    input_items: ResponseInputParam = list(history or [])
    input_items.append({"role": "user", "content": message})

    images: list[dict] = []
    conn = get_connection()
    try:
        for _ in range(max_steps):
            stream = get_client().responses.create(
                model=MODEL,
                instructions=SYSTEM_PROMPT,
                input=input_items,
                tools=TOOLS,
                stream=True,
            )

            content_parts: list[str] = []
            # call_id -> {"name": ..., "arguments": ...}; populated once each
            # function_call item completes (response.output_item.done already
            # carries the fully-accumulated arguments string, so there's no
            # need to accumulate response.function_call_arguments.delta too).
            tool_calls: dict[str, dict] = {}
            for event in stream:
                if event.type == "response.output_text.delta":
                    content_parts.append(event.delta)
                    yield {"type": "token", "text": event.delta}
                elif (
                    event.type == "response.output_item.done"
                    and event.item.type == "function_call"
                ):
                    tool_calls[event.item.call_id] = {
                        "name": event.item.name,
                        "arguments": event.item.arguments,
                    }

            full_content = "".join(content_parts)

            if not tool_calls:
                input_items.append({"role": "assistant", "content": full_content})
                yield {
                    "type": "done",
                    "reply": full_content,
                    "history": input_items,
                    "images": images,
                }
                return

            for call_id, tc in tool_calls.items():
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    }
                )

            for call_id, tc in tool_calls.items():
                arguments = json.loads(tc["arguments"])
                if tc["name"] == "search_documents":
                    yield {
                        "type": "status",
                        "text": f"Searching for “{arguments.get('query', '')}”…",
                    }
                elif tc["name"] == "factor_plot":
                    yield {
                        "type": "status",
                        "text": f"Running factor regression for {arguments.get('ticker', '')}…",
                    }
                implementation = TOOL_IMPLEMENTATIONS[tc["name"]]
                result = implementation(conn, **arguments)
                if tc["name"] == "factor_plot":
                    parsed = json.loads(result)
                    images.append({"ticker": parsed["ticker"], "data": parsed["image"]})
                    result = json.dumps(
                        {
                            "status": f"Factor exposure chart generated for {parsed['ticker']}."
                        }
                    )
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": result,
                    }
                )

        yield {
            "type": "done",
            "reply": "I wasn't able to finish that request in time.",
            "history": input_items,
            "images": images,
        }
    finally:
        conn.close()
