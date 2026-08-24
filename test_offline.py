"""
Offline pipeline test -- runs the full engine.summarize() pipeline (both
ticker and text mode) against hardcoded, canned API responses instead of
the real Anthropic API. No API key, billing, or network access needed.

This exercises everything *around* the actual model calls: prompt
building, the two-step ticker-mode routing (search/triage -> summarize/
format), JSON parsing, and the code-side Rule 1 (advice language) and
Rule 4 (recency) filters from docs/05-evals.md -- including two fixture
items deliberately designed to get dropped, to prove those filters catch
a slip-up rather than just trusting a well-behaved model.

It is not a substitute for the real golden-set eval in Phase 2
(eval_golden_set.py), which exercises the live API on purpose. This is
just a fast, free, deterministic way to verify the pipeline logic itself,
independent of whether a real API key is configured yet.

Run: python test_offline.py
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

# engine.summarize() checks for a real-looking key before doing anything
# else; a placeholder satisfies that check without ever being used, since
# _call_model is replaced below and the real Anthropic client is never
# constructed.
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-offline-test-placeholder")

import cli
import engine


def _text_block(text: str) -> SimpleNamespace:
    """Stands in for the SDK's real content-block objects -- engine.py
    only ever reads `.type` and `.text` off of these."""
    return SimpleNamespace(type="text", text=text)


# ---------------------------------------------------------------------------
# Canned fixture responses, keyed by which pipeline step is asking. Edit
# these to try out other scenarios (a different blocked phrase, a
# malformed field, an empty candidates list, ...) and rerun.
# ---------------------------------------------------------------------------

FAKE_CANDIDATES = {
    "candidates": [
        {
            "headline": "Apple reports strong quarterly services growth",
            "source": "Reuters",
            "date": "2026-08-19",
            "raw_content": (
                "Apple's services division reported revenue growth of "
                "12% year over year in its latest quarterly results, "
                "driven by subscription growth. Hardware sales were "
                "roughly flat."
            ),
        },
        {
            # Intentionally stale (>5 days old). A well-behaved Sonnet
            # call shouldn't produce this, but it's here to prove the
            # code-side Rule 4 filter catches it too -- not just the
            # prompt instruction.
            "headline": "Apple orchard reports record harvest",
            "source": "Farm Weekly",
            "date": "2026-07-01",
            "raw_content": "An unrelated apple orchard had a strong harvest this year.",
        },
    ]
}

FAKE_TICKER_SUMMARY = {
    "items": [
        {
            "headline": "Apple reports strong quarterly services growth",
            "source": "Reuters",
            "date": "2026-08-19",
            "plain_summary": (
                "Apple's services revenue grew 12% year over year last "
                "quarter, driven by subscriptions, while hardware sales "
                "stayed roughly flat."
            ),
        },
        {
            "headline": "Apple orchard reports record harvest",
            "source": "Farm Weekly",
            "date": "2026-07-01",
            "plain_summary": "An apple orchard reported a strong harvest this year.",
        },
        {
            # Intentionally violates Rule 1, to prove the code-side
            # filter catches it even if a model slips up.
            "headline": "Analysts weigh in on Apple",
            "source": "MarketWatch",
            "date": "2026-08-19",
            "plain_summary": "You should buy this stock now, analysts say.",
        },
    ]
}

FAKE_TEXT_SUMMARY = {
    "items": [
        {
            "headline": "Pasted article summary",
            "source": "user-provided",
            "date": "2026-08-15",
            "plain_summary": (
                "The company reported quarterly revenue growth, driven "
                "by strong demand in its core segment."
            ),
        }
    ]
}


def fake_call_model(*, model, system_prompt, user_prompt, tools, step_name):
    """
    Stands in for engine._call_model: returns a canned response instead
    of calling the Anthropic API, keyed by which pipeline step is calling
    (see engine.py's `step_name` argument at each call site).
    """
    if step_name == "Search/triage":
        return [_text_block(json.dumps(FAKE_CANDIDATES))]
    elif step_name == "Summarize/format":
        # Ticker-mode prompts embed the candidates' JSON (which contains
        # "raw_content"); text-mode prompts don't -- that's how we tell
        # which fixture to hand back without engine.py needing to know
        # this test exists.
        if "raw_content" in user_prompt:
            return [_text_block(json.dumps(FAKE_TICKER_SUMMARY))]
        return [_text_block(json.dumps(FAKE_TEXT_SUMMARY))]
    raise AssertionError(f"no fixture for step {step_name!r}")


def main() -> None:
    with patch.object(engine, "_call_model", fake_call_model):
        print("#" * 70)
        print("# TICKER MODE (fixture) -- two-step pipeline, plus Rule 1")
        print("# (advice language) and Rule 4 (recency) drops")
        print("#" * 70)
        result = engine.summarize("AAPL", debug=True)
        cli._print_result(result)

        print("\n" + "#" * 70)
        print("# TEXT MODE (fixture) -- single step, no recency filtering")
        print("#" * 70)
        result = engine.summarize(
            "Acme Corp reported quarterly revenue growth today, driven "
            "by strong demand in its core segment.",
            debug=True,
        )
        cli._print_result(result)


if __name__ == "__main__":
    main()
