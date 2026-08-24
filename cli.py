"""
Command-line entry point for the financial news summarizer.

Thin wrapper around engine.summarize() -- all the actual logic (API calls,
JSON parsing, safety/recency filtering) lives in engine.py. This file only
handles argument parsing and terminal output. See docs/01-architecture.md.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

import engine


def _print_result(result: engine.SummaryResult) -> None:
    print(f"\nQuery: {result.query} ({result.query_type})")
    print(f"Generated: {result.generated_at}")

    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"  - {warning}")

    if not result.items:
        print("\nNo news items found.")
        return

    print(f"\n{len(result.items)} item(s):\n")
    for i, item in enumerate(result.items, start=1):
        print(f"{i}. {item.headline}")
        print(f"   Source: {item.source}   Date: {item.date}")
        print(f"   {item.plain_summary}")
        if item.glossary:
            print("   Terms:")
            for entry in item.glossary:
                print(f"     - {entry.term}: {entry.definition}")
        print()


def main() -> None:
    load_dotenv()  # populates ANTHROPIC_API_KEY (and friends) from .env, if present

    parser = argparse.ArgumentParser(
        description="Summarize financial news for a stock ticker or pasted article text."
    )
    parser.add_argument(
        "query",
        help='A stock ticker (e.g. "AAPL") or a block of pasted article text.',
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Log raw tool-call activity (search queries/results) before the final summary.",
    )
    args = parser.parse_args()

    try:
        result = engine.summarize(args.query, debug=args.debug)
    except engine.EngineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    _print_result(result)


if __name__ == "__main__":
    main()
