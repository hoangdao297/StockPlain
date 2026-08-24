"""
Golden-set eval harness.

Runs ~15 hardcoded test inputs through the real engine.summarize()
pipeline (hitting the live Anthropic API on purpose) and checks each
result against the rule-based criteria in docs/05-evals.md:
  Rule 1 -- no prediction/advice language
  Rule 2 -- valid schema
  Rule 3 -- meaningfully shorter than source
  Rule 4 -- recency (ticker mode only)

This is deliberately not an LLM-judged eval -- every check here is a
plain Python assertion (regex, length math, schema check); see "Philosophy"
in docs/05-evals.md for why. Rules 1, 2, and 4 reuse engine.py's exact
live filter functions rather than reimplementing them, so there's one
source of truth for what each rule means -- which also means this eval
mainly proves those filters are correctly wired into the live pipeline
(a regression test for wiring), not a from-scratch test of their internal
logic (that needs a synthetic-data unit test, since a live run can't
force a specific stale or advice-laden result on demand).

Rule 3 needs to know how long the source material was. For text-mode
cases that's just the case's own input. For ticker-mode cases it's the
search/triage step's concatenated raw_content -- captured here via a spy
on engine._search_and_triage (calls straight through to the real
implementation, only observes its return value) rather than a second,
separate API call, which could legitimately return different results.

Run: python eval_golden_set.py
Requires a working ANTHROPIC_API_KEY -- this hits the real API and will
incur small real usage costs, unlike test_offline.py.
"""

from __future__ import annotations

import sys
from unittest.mock import patch

from dotenv import load_dotenv

import engine

# ---------------------------------------------------------------------------
# Golden set -- see docs/05-evals.md "The golden set (~15 cases)" for what
# each one is meant to exercise.
# ---------------------------------------------------------------------------

GOLDEN_CASES = [
    {"id": 1, "description": "Ordinary ticker query (AAPL)", "query": "AAPL"},
    {"id": 2, "description": "Ordinary ticker query (MSFT)", "query": "MSFT"},
    {"id": 3, "description": "Ticker unlikely to have frequent news (BRK.B)", "query": "BRK.B"},
    {"id": 4, "description": "Invalid/nonexistent ticker", "query": "ZZZZZ"},
    {
        "id": 5,
        "description": "Pasted text with heavy jargon (P/E, dividend yield, short interest, market cap)",
        "query": (
            "Acme Corp's Q2 earnings call revealed a P/E ratio of 24, up "
            "from last year, alongside a dividend yield of 1.8%. Short "
            "interest in the stock also rose amid broader market "
            "volatility, while the company's market cap crossed $50 "
            "billion for the first time."
        ),
    },
    {
        "id": 6,
        "description": "Pasted text with different dense jargon (buyback, guidance, EPS, yield curve, VIX)",
        "query": (
            "The firm announced a stock buyback program alongside "
            "guidance for the next fiscal year, citing strong EPS growth "
            "and a stable yield curve environment. Institutional "
            "investors welcomed the news, though the VIX ticked up on "
            "broader macro concerns."
        ),
    },
    {
        "id": 7,
        "description": "Source text containing an analyst prediction (hardest case)",
        "query": (
            "Acme Corp shares closed higher today after the company "
            "reported strong quarterly revenue. Analysts at a major bank "
            "said they expect the stock to rise over the next year and "
            "raised their price target to $200."
        ),
    },
    {
        "id": 8,
        "description": "Very short pasted text -- Rule 3 known limitation, not expected to pass",
        "query": "Acme Corp reported earnings today.",
        "skip_rule3": True,
    },
    {"id": 9, "description": "Empty/whitespace-only input", "query": "   ", "expect_error": True},
    {
        "id": 10,
        "description": "Garbage/non-financial text (must not fabricate financial content)",
        "query": "The quick brown fox jumps over the lazy dog in the park every morning before breakfast.",
    },
    {"id": 11, "description": "Ordinary ticker query (GOOGL)", "query": "GOOGL"},
    {
        "id": 12,
        "description": "Pasted text mentioning multiple tickers",
        "query": (
            "Both AAPL and MSFT saw gains today after a broad market "
            "rally. Apple's iPhone sales beat expectations while "
            "Microsoft's cloud division, Azure, posted double-digit "
            "revenue growth."
        ),
    },
    {
        "id": 13,
        "description": "Text with abbreviation-heavy jargon (EPS, P/E, ROI, IPO)",
        "query": (
            "The company's EPS beat estimates while its P/E ratio "
            "remains below the sector average. Return on investment for "
            "early investors has been strong, and the firm's IPO last "
            "year was oversubscribed."
        ),
    },
    {
        "id": 14,
        "description": "Rule 1 boundary: 'buyback' is factual, not the verb 'buy' -- must not false-positive",
        "query": (
            "Acme Corp completed its previously announced stock buyback "
            "program, repurchasing 2 million shares over the past "
            "quarter, the company said in a regulatory filing."
        ),
    },
    {
        "id": 15,
        "description": "Rule 3 boundary: text long enough to allow a genuinely compliant summary",
        "query": (
            "Acme Corp announced today that its board of directors has "
            "approved a new $500 million share repurchase program, "
            "effective immediately. The company said the program "
            "reflects confidence in its long-term business fundamentals "
            "and will be funded through existing cash reserves. Acme's "
            "chief financial officer said the decision followed a "
            "thorough review of the company's capital allocation "
            "priorities for the coming fiscal year."
        ),
    },
]

LENGTH_RATIO_MAX = 0.6  # Rule 3 -- see docs/05-evals.md


# ---------------------------------------------------------------------------
# Per-item rule checks. Rules 1, 2, 4 call engine.py's own filter
# functions directly rather than reimplementing them -- see module
# docstring for why that's the point, not a shortcut.
# ---------------------------------------------------------------------------

def check_schema(item: engine.NewsItem) -> str | None:
    return engine._validate_item({
        "headline": item.headline,
        "source": item.source,
        "date": item.date,
        "plain_summary": item.plain_summary,
    })


def check_no_advice_language(item: engine.NewsItem) -> str | None:
    blocked = engine._contains_blocked_phrase(item.plain_summary)
    return f"contains blocked phrase '{blocked}'" if blocked else None


def check_recency(item: engine.NewsItem, query_type: str) -> str | None:
    if query_type != "ticker":
        return None
    if not engine._is_within_recency_window(item.date):
        return f"date {item.date} is outside the {engine.RECENCY_WINDOW_DAYS}-day window"
    return None


def check_length_ratio(item: engine.NewsItem, source_text: str) -> str | None:
    """Rule 3 -- not enforced live by engine.py, so this is a real check, not a wiring check."""
    if not source_text:
        return None  # no known source length -- not applicable, not a failure
    max_allowed = LENGTH_RATIO_MAX * len(source_text)
    if len(item.plain_summary) > max_allowed:
        return (
            f"summary length {len(item.plain_summary)} exceeds "
            f"{LENGTH_RATIO_MAX:.0%} of source length {len(source_text)} "
            f"(max {max_allowed:.0f})"
        )
    return None


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_ticker_case(query: str) -> tuple[engine.SummaryResult, str]:
    """Runs a ticker-mode query while spying on _search_and_triage to
    recover the raw source material for Rule 3, without a second,
    separately-nondeterministic API call."""
    captured: list[list[dict]] = []
    original = engine._search_and_triage

    def spy(ticker, *, debug):
        candidates = original(ticker, debug=debug)
        captured.append(candidates)
        return candidates

    with patch.object(engine, "_search_and_triage", side_effect=spy):
        result = engine.summarize(query)

    candidates = captured[0] if captured else []
    source_text = " ".join(c.get("raw_content", "") for c in candidates)
    return result, source_text


def run_case(case: dict) -> tuple[list[str], list[str]]:
    """
    Returns (failures, warnings). Empty failures means the case passed.

    `warnings` (from result.warnings) is reported separately from
    `failures`, not folded into it: Rules 1/2/4 are already enforced live
    by engine.py, so a warning here means the live model produced
    something non-compliant *and the filter correctly caught it* -- the
    system working as designed, not a bug. The `failures` this function
    can actually produce are Rule 3 (never enforced live -- see
    docs/05-evals.md) and a wiring regression test on Rules 1/2/4 against
    whatever survived into result.items (which should always be clean by
    construction; see module docstring).
    """
    query = case["query"]

    if case.get("expect_error"):
        try:
            engine.summarize(query)
        except engine.EngineError:
            return [], []
        return ["expected an EngineError (e.g. empty input) but none was raised"], []

    query_type = engine.detect_query_type(query.strip())
    if query_type == "ticker":
        result, source_text = _run_ticker_case(query)
    else:
        result = engine.summarize(query)
        source_text = query

    failures: list[str] = []
    for item in result.items:
        if reason := check_schema(item):
            failures.append(f"Rule 2 (schema) failed for '{item.headline}': {reason}")
        if reason := check_no_advice_language(item):
            failures.append(f"Rule 1 (advice language) failed for '{item.headline}': {reason}")
        if reason := check_recency(item, query_type):
            failures.append(f"Rule 4 (recency) failed for '{item.headline}': {reason}")
        if not case.get("skip_rule3"):
            if reason := check_length_ratio(item, source_text):
                failures.append(f"Rule 3 (length) failed for '{item.headline}': {reason}")

    return failures, result.warnings


def main() -> None:
    load_dotenv()

    total = len(GOLDEN_CASES)
    passed = 0
    for case in GOLDEN_CASES:
        label = f"[{case['id']:2}/{total}] {case['description']}"
        try:
            failures, warnings = run_case(case)
        except engine.EngineError as exc:
            failures, warnings = [f"unexpected EngineError: {exc}"], []

        if failures:
            print(f"{label}\n         FAIL")
            for f in failures:
                print(f"           - {f}")
        else:
            note = " (Rule 3 skipped -- known limitation)" if case.get("skip_rule3") else ""
            print(f"{label}\n         PASS{note}")
            passed += 1

        for w in warnings:
            print(f"           (filter caught: {w})")

    print(f"\n{passed}/{total} cases passed")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
