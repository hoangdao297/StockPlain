"""
Core summarization engine.

This is the only module that talks to the Anthropic API. cli.py (Phase 1)
and, later, app.py (Phase 3) both call summarize() here and never duplicate
this logic -- see docs/01-architecture.md.

Ticker queries run a two-model pipeline (see docs/03-tool-use.md):
  1. Search & triage (Sonnet 5 + web_search) -- finds genuinely relevant,
     recent news and extracts raw factual content. Does not write the
     final summary.
  2. Summarize & format (Haiku 4.5, no tool) -- turns that raw content
     (or, in text mode, the user's pasted text) into the final compliant
     JSON. Never searches; only ever writes from what it's given.
This splits "found something real" (needs the stronger model + a tool)
from "wrote it correctly" (a fixed, repeatable formatting task that
doesn't need the stronger, more expensive model on every call).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic

import glossary
from glossary import GlossaryEntry

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent
_SKILL_DIR = _PROJECT_ROOT / "skills" / "financial-news-summarizer"
SUMMARIZE_PROMPT_PATH = _SKILL_DIR / "SKILL.md"
SEARCH_PROMPT_PATH = _SKILL_DIR / "SEARCH_TRIAGE.md"

# Two separate models for two separate jobs -- both overridable via env
# var without a code change. Sonnet does the harder work (search, judge
# relevance/recency); Haiku does the cheaper, repeatable work (write the
# final compliant summary). See module docstring.
SEARCH_MODEL_NAME = os.environ.get("ANTHROPIC_SEARCH_MODEL", "claude-sonnet-5")
SUMMARY_MODEL_NAME = os.environ.get("ANTHROPIC_SUMMARY_MODEL", "claude-haiku-4-5-20251001")

# Server-side web search tool -- Anthropic runs the actual search, no
# separate search API/key needed. Only ever attached to the search/triage
# call, never the summarize/format call. See docs/03-tool-use.md.
WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}

# How many days old a ticker-mode news item is allowed to be before it's
# dropped. Enforced twice: by the search/triage prompt itself, and again
# here in code as the final guarantee. Text-mode summaries are exempt --
# see docs/05-evals.md Rule 4.
RECENCY_WINDOW_DAYS = 5

# Rule 1 blocklist: phrases that read as a prediction or investment advice.
# Checked in code, not just requested in the prompt -- the model is never
# trusted alone on this. See docs/05-evals.md for the full rationale and
# for how this list is expected to grow over time.
BLOCKED_PHRASES = [
    # direct recommendations
    "buy", "sell", "hold", "should invest", "should buy", "should sell",
    "is a good investment", "is a bad investment", "is a buy", "is a sell",
    # predictions
    "will rise", "will fall", "will surge", "will drop", "expected to rise",
    "expected to fall", "is likely to", "is set to soar", "poised to",
    # advice-adjacent analyst language, even when reporting on it loosely
    "price target", "outperform", "underperform", "overweight", "underweight",
    "strong buy", "recommend", "recommendation",
]

REQUIRED_ITEM_KEYS = ("headline", "source", "date", "plain_summary")


# ---------------------------------------------------------------------------
# Errors -- see docs/01-architecture.md "Error handling philosophy": these
# are meant to propagate to the caller with a clear message, never be
# caught-and-ignored.
# ---------------------------------------------------------------------------

class EngineError(Exception):
    """Base class for all engine failures."""


class APICallError(EngineError):
    """A call to the Anthropic API itself failed (network, auth, rate limit, ...)."""


class ResponseParseError(EngineError):
    """A model response wasn't valid JSON matching the expected schema."""


# ---------------------------------------------------------------------------
# Data shapes -- mirrors the canonical schema in docs/04-api-schema.md.
# GlossaryEntry itself lives in glossary.py (imported above), not here --
# see that module's docstring for why.
# ---------------------------------------------------------------------------

@dataclass
class NewsItem:
    headline: str
    source: str
    date: str
    plain_summary: str
    glossary: list[GlossaryEntry] = field(default_factory=list)


@dataclass
class SummaryResult:
    query: str
    query_type: str          # "ticker" or "text"
    generated_at: str        # ISO 8601 timestamp
    items: list[NewsItem]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Input classification
# ---------------------------------------------------------------------------

# A short, space-free, letters(-only, optionally with a ".B"/"-B" class
# suffix) token, e.g. "AAPL", "BRK.B", "BRK-B".
_TICKER_RE = re.compile(r"^[A-Za-z]{1,5}([.\-][A-Za-z]{1,2})?$")


def detect_query_type(query: str) -> str:
    """
    "ticker" for something that looks like a company symbol, "text" for
    anything else (i.e. contains whitespace or is longer/more varied than
    a symbol could plausibly be). Intentionally simple -- an invalid
    ticker is the search step's problem to report as "no news found," not
    this function's problem to reject. See docs/03-tool-use.md.
    """
    stripped = query.strip()
    return "ticker" if _TICKER_RE.match(stripped) else "text"


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def _load_prompt(path: Path) -> str:
    if not path.exists():
        raise EngineError(f"System prompt file not found at {path}")
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Shared response helpers
# ---------------------------------------------------------------------------

_LEADING_FENCE_RE = re.compile(r"^```(?:json)?\s*")


def _parse_json_response(raw_text: str, step_name: str) -> dict[str, Any]:
    """
    Extracts and parses a JSON object from a model response. Both prompts
    ask for raw JSON with no commentary, but the model is never trusted
    to actually comply -- found via live testing, not assumed: Haiku
    sometimes fences the JSON *and then appends a trailing paragraph*
    after the closing fence (e.g. explaining a placeholder value it
    picked), which a naive "strip the fence markers" approach doesn't
    catch, since that trailing text isn't part of the fence syntax at
    all. json.loads() then fails on "Extra data" -- a parse failure that
    looks like garbage output but is actually just unstripped prose.

    The robust fix: only trust that a JSON object exists *somewhere* in
    the response, starting at the first "{". json.JSONDecoder.raw_decode
    parses exactly one JSON value from that point and reports where it
    ended, so anything after it -- a trailing fence marker, trailing
    commentary, anything -- is simply never looked at, rather than
    needing to be anticipated and stripped in advance.
    """
    if not raw_text.strip():
        raise ResponseParseError(f"{step_name} step returned an empty response.")

    text = _LEADING_FENCE_RE.sub("", raw_text.strip())
    brace_index = text.find("{")
    if brace_index == -1:
        raise ResponseParseError(
            f"Could not find a JSON object in the {step_name} response.\n"
            f"Raw response was:\n{raw_text}"
        )

    try:
        parsed, _ = json.JSONDecoder().raw_decode(text, brace_index)
    except json.JSONDecodeError as exc:
        raise ResponseParseError(
            f"Could not parse {step_name} response as JSON: {exc}\n"
            f"Raw response was:\n{raw_text}"
        ) from exc

    return parsed


def _extract_final_text(content_blocks: list[Any]) -> str:
    """
    A response that used web_search mixes preamble text (e.g. "I'll
    search for...") with server_tool_use / web_search_tool_result blocks
    ahead of the model's actual final answer. Only text blocks that come
    *after* the last tool-related block are the answer we want to parse
    as JSON -- text before that is the model narrating its search, not
    data for us. If no tool was used (the summarize/format call never
    gets one), there's only one text block and this is a no-op.
    """
    last_tool_index = -1
    for i, block in enumerate(content_blocks):
        if getattr(block, "type", None) in ("server_tool_use", "web_search_tool_result"):
            last_tool_index = i

    relevant_blocks = content_blocks[last_tool_index + 1:]
    text_parts = [b.text for b in relevant_blocks if getattr(b, "type", None) == "text"]
    return "\n".join(text_parts).strip()


def _print_debug_blocks(content_blocks: list[Any], label: str) -> None:
    """
    Logs the raw activity of one API call (search queries issued, search
    result titles/URLs returned, or just the final text if no tool was
    used) before the pipeline moves on. Never logs the API key or request
    headers -- only response content. See docs/03-tool-use.md.
    """
    print(f"\n----- DEBUG: {label} -----")
    for block in content_blocks:
        block_type = getattr(block, "type", "unknown")
        if block_type == "server_tool_use":
            print(f"[search query] {block.input.get('query')!r}")
        elif block_type == "web_search_tool_result":
            content = block.content
            if isinstance(content, list):
                for result in content:
                    title = getattr(result, "title", "?")
                    url = getattr(result, "url", "?")
                    print(f"  [result] {title} -- {url}")
            else:
                print(f"  [search error] {content}")
        elif block_type == "text":
            print(f"[text] {block.text}")
    print("----- END DEBUG -----\n")


def _call_model(*, model: str, system_prompt: str, user_prompt: str,
                 tools: list[dict[str, Any]], step_name: str) -> list[Any]:
    """Shared low-level call wrapper; raises APICallError with a message
    naming which pipeline step failed, so a failure is traceable to a
    specific model/role rather than just "the API call failed"."""
    try:
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system_prompt,
            tools=tools,
            messages=[{"role": "user", "content": user_prompt}],
        )
    except anthropic.AnthropicError as exc:
        raise APICallError(f"{step_name} API call failed: {exc}") from exc
    return response.content


# ---------------------------------------------------------------------------
# Step 1: search & triage (ticker mode only)
# ---------------------------------------------------------------------------

def _search_and_triage(ticker: str, *, debug: bool) -> list[dict[str, Any]]:
    """
    Sonnet 5 + web_search finds and triages candidate news items, filtered
    to genuinely relevant and within the recency window. Returns raw
    candidate dicts (headline, source, date, raw_content) -- NOT the final
    schema; the summarize step turns these into compliant items. See
    docs/03-tool-use.md and skills/financial-news-summarizer/SEARCH_TRIAGE.md.
    """
    system_prompt = _load_prompt(SEARCH_PROMPT_PATH)
    today = datetime.now().strftime("%Y-%m-%d")
    user_prompt = (
        f"Today's date is {today}. Find recent news (published within "
        f"the last {RECENCY_WINDOW_DAYS} days of today) about the stock "
        f'ticker "{ticker}" per your instructions.'
    )

    content_blocks = _call_model(
        model=SEARCH_MODEL_NAME,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=[WEB_SEARCH_TOOL],
        step_name="Search/triage",
    )

    if debug:
        _print_debug_blocks(content_blocks, "STEP 1: Search & Triage (Sonnet 5)")

    raw_text = _extract_final_text(content_blocks)
    parsed = _parse_json_response(raw_text, "search/triage")

    if "candidates" not in parsed:
        raise ResponseParseError(
            "Search/triage response JSON is missing the required "
            f"'candidates' key.\nRaw response was:\n{raw_text}"
        )

    return parsed["candidates"]


# ---------------------------------------------------------------------------
# Step 2: summarize & format
# ---------------------------------------------------------------------------

def _build_summarize_prompt_from_candidates(candidates: list[dict[str, Any]]) -> str:
    candidates_json = json.dumps(candidates, indent=2)
    return (
        "The following news items were already found and verified as "
        "genuine, relevant, and recent by an earlier research step. Do "
        "not search for anything further -- write a compliant summary "
        "for each item below, per your instructions. Carry each item's "
        "headline, source, and date through exactly as given; write a "
        "fresh plain_summary from its raw_content.\n\n"
        f"{candidates_json}"
    )


def _build_summarize_prompt_from_text(text: str) -> str:
    # Today's date is included so the model has something real to fall
    # back on if the pasted text doesn't state a date itself (SKILL.md
    # Hard Rule 7) -- found necessary via live testing, where its absence
    # led to a fabricated, incorrect placeholder date.
    today = datetime.now().strftime("%Y-%m-%d")
    return (
        f"Today's date is {today}. Summarize the following article text "
        "per your instructions. Do not search the web -- work only from "
        "the text below.\n\n"
        f"---\n{text}\n---"
    )


def _summarize_and_format(user_prompt: str, *, debug: bool) -> str:
    """
    Haiku 4.5 turns either curated search candidates or pasted text into
    the canonical items JSON. No tool use here -- this step only ever
    writes from material it's already been given.
    """
    system_prompt = _load_prompt(SUMMARIZE_PROMPT_PATH)

    content_blocks = _call_model(
        model=SUMMARY_MODEL_NAME,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=[],
        step_name="Summarize/format",
    )

    if debug:
        _print_debug_blocks(content_blocks, "STEP 2: Summarize & Format (Haiku 4.5)")

    return _extract_final_text(content_blocks)


# ---------------------------------------------------------------------------
# Final validation & filtering (applies to the summarize step's output,
# regardless of which mode produced the input to it)
# ---------------------------------------------------------------------------

def _validate_item(raw_item: dict[str, Any]) -> str | None:
    """Rule 2 (schema). Returns a failure reason, or None if valid."""
    for key in REQUIRED_ITEM_KEYS:
        if not raw_item.get(key):
            return f"missing or empty required field '{key}'"
    try:
        datetime.strptime(raw_item["date"], "%Y-%m-%d")
    except ValueError:
        return f"date '{raw_item['date']}' is not in YYYY-MM-DD format"
    return None


def _contains_blocked_phrase(text: str) -> str | None:
    """Rule 1 (no prediction/advice language). Returns the matched phrase, or None."""
    for phrase in BLOCKED_PHRASES:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, text, re.IGNORECASE):
            return phrase
    return None


def _is_within_recency_window(date_str: str) -> bool:
    """Rule 4 (recency, ticker-mode only)."""
    item_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    return (datetime.now().date() - item_date).days <= RECENCY_WINDOW_DAYS


def _parse_and_filter(raw_text: str, query_type: str) -> tuple[list[NewsItem], list[str]]:
    """
    Parses the summarize step's JSON, validates schema (Rule 2), and
    applies the code-side safety (Rule 1) and recency (Rule 4) filters --
    see docs/05-evals.md. Returns the surviving items plus human-readable
    warnings for anything dropped. Only raises for a genuine parse
    failure (a bug to surface); a rule failure is an expected, handled
    outcome that shows up in `warnings`, not an exception.
    """
    parsed = _parse_json_response(raw_text, "summarize/format")

    if "items" not in parsed:
        raise ResponseParseError(
            "Summarize/format response JSON is missing the required "
            f"'items' key.\nRaw response was:\n{raw_text}"
        )

    items: list[NewsItem] = []
    warnings: list[str] = []

    for raw_item in parsed["items"]:
        reason = _validate_item(raw_item)
        if reason:
            warnings.append(f"1 item dropped: invalid schema ({reason})")
            continue

        blocked = _contains_blocked_phrase(raw_item["plain_summary"])
        if blocked:
            warnings.append(f"1 item dropped: contained investment-advice language ('{blocked}')")
            continue

        if query_type == "ticker" and not _is_within_recency_window(raw_item["date"]):
            warnings.append("1 item dropped: older than 5-day recency window")
            continue

        items.append(NewsItem(
            headline=raw_item["headline"],
            source=raw_item["source"],
            date=raw_item["date"],
            plain_summary=raw_item["plain_summary"],
        ))

    return items, warnings


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def summarize(query: str, *, debug: bool = False) -> SummaryResult:
    """
    Summarize financial news for `query`, which may be a stock ticker or
    pasted article text (auto-detected -- see detect_query_type()).

    Ticker queries run the two-step pipeline (search/triage, then
    summarize/format); text queries skip straight to summarize/format.
    See the module docstring and docs/03-tool-use.md.

    Raises APICallError if either Anthropic API call fails, and
    ResponseParseError if a model response isn't valid, schema-matching
    JSON. Never returns a partially-built or guessed-at result for either
    failure -- see docs/01-architecture.md.
    """
    query = query.strip()
    if not query:
        raise EngineError("Query is empty.")

    # Checked explicitly, up front: the SDK's own error for a missing key
    # is a bare TypeError raised deep in request-building, not an
    # anthropic.AnthropicError -- it wouldn't be caught by the except
    # clauses in _call_model, and "TypeError" mid-traceback is not a
    # clear message.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise EngineError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and "
            "add your key (see README.md)."
        )

    query_type = detect_query_type(query)

    if query_type == "ticker":
        candidates = _search_and_triage(query, debug=debug)
        if not candidates:
            # Nothing relevant/recent was found -- skip the second call
            # entirely rather than spend tokens asking Haiku to summarize
            # nothing.
            raw_text = json.dumps({"items": []})
        else:
            user_prompt = _build_summarize_prompt_from_candidates(candidates)
            raw_text = _summarize_and_format(user_prompt, debug=debug)
    else:
        user_prompt = _build_summarize_prompt_from_text(query)
        raw_text = _summarize_and_format(user_prompt, debug=debug)

    items, warnings = _parse_and_filter(raw_text, query_type)

    # Glossary injection runs after the safety/recency filters, not
    # before -- no reason to spend embedding work on an item that's about
    # to be dropped. See docs/01-architecture.md pipeline step 5 and
    # docs/02-rag.md.
    for item in items:
        glossary.inject_definitions(item)

    return SummaryResult(
        query=query,
        query_type=query_type,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        items=items,
        warnings=warnings,
    )
