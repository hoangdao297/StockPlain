# 03 — Tool use (web_search) & the two-model pipeline

## Two models, two jobs

Ticker queries run through two separate API calls, each with a different
model and a different responsibility:

| Step | Model | Tool | Job |
|------|-------|------|-----|
| 1. Search & triage | Sonnet 5 | `web_search` | Find genuinely relevant, recent news; extract raw facts. Never writes the final summary. |
| 2. Summarize & format | Haiku 4.5 | none | Turn raw facts (or, in text mode, the user's pasted text) into the final compliant JSON. Never searches. |

The split follows the shape of the work: finding-and-judging-relevance
needs a stronger model and a tool, and only has to happen once per query;
writing-a-compliant-summary is a repeatable, well-specified formatting
task that doesn't need the stronger (and more expensive) model to do well.
Text-mode queries skip step 1 entirely — there's nothing to search for,
so it's a single Haiku 4.5 call.

Each step has its own system prompt, loaded from its own file:
- Step 1: [`skills/financial-news-summarizer/SEARCH_TRIAGE.md`](../skills/financial-news-summarizer/SEARCH_TRIAGE.md)
- Step 2: [`skills/financial-news-summarizer/SKILL.md`](../skills/financial-news-summarizer/SKILL.md)

## What tool is used

Anthropic's hosted `web_search` server tool, attached only to the step 1
(search/triage) call. "Hosted" / "server-side" means Anthropic runs the
actual search — the app declares the tool is available and Claude decides
when to invoke it; the app never implements search logic or holds a
separate search API key. This matters for
[06-containerization-deployment.md](06-containerization-deployment.md): the
only credential the container needs is `ANTHROPIC_API_KEY`.

The step 2 (summarize/format) call never gets this tool — see
[01-architecture.md](01-architecture.md): it only ever writes from
material it's already been handed, by design, so there's no path for it
to go find its own ungrounded content.

## Step 1: search & triage

### Request shape (conceptual)

```python
response = client.messages.create(
    model=SEARCH_MODEL_NAME,        # Sonnet 5
    system=SEARCH_TRIAGE_PROMPT,    # contents of SEARCH_TRIAGE.md
    tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
    messages=[{"role": "user", "content": build_search_prompt(ticker, today)}],
)
```

(`max_uses` caps how many searches one query can trigger, for cost and
latency. Exact tool `type` string is versioned by Anthropic and should be
checked against current docs before relying on it long-term.)

### Passing "today" to the model

Claude has no reliable built-in sense of the current date, so the 5-day
recency rule (SEARCH_TRIAGE.md) is unenforceable unless the model is told
what "today" is. The step 1 user prompt includes the real current date
(from `datetime.now()` on the machine running the app, formatted
`YYYY-MM-DD`) directly, e.g.:

```
Today's date is 2026-08-20. Find recent news (published within the last
5 days of today) about the stock ticker "AAPL" per your instructions.
```

This is why the recency window is expressed as "last N days of today,"
not a fixed calendar date — the prompt is regenerated with the real date
on every call, so it stays correct without any code changes as time passes.

The `web_search` tool itself has no date-range parameter to pass
server-side, so recency isn't something the tool call can enforce directly
— it's the model filtering by the date it was told, then code
double-checking that filtering afterward (see [05-evals.md](05-evals.md)
Rule 4). Same "prompt is a request, code is the guarantee" pattern used
throughout this project.

**Text-mode prompts get today's date too**, for a different reason: found
via live testing, when pasted text doesn't state a date at all, Haiku
would otherwise have nothing to fall back on and would invent one (in one
observed case, a plausible-looking but simply wrong `2024-01-01`). Passing
the real date gives it a grounded fallback — see SKILL.md Hard Rule 7.

### What happens for a ticker query, step 1

1. The user message asks Sonnet to find recent news for the given ticker,
   as of the given date.
2. Claude decides to call `web_search` (possibly more than once) — this
   happens server-side; the app doesn't manage a call/result loop itself
   the way it would for a client-side tool. The final `response` already
   contains both the tool-use step(s) and the model's synthesized answer.
3. The response's content blocks include the search tool-use/tool-result
   blocks *and* a final text block: JSON with a `candidates` list (see
   SEARCH_TRIAGE.md's output format) — not the final `items` schema.
   `engine.py` only needs that final text block for normal operation.
4. If `candidates` comes back empty, `engine.py` skips step 2 entirely —
   there's nothing to summarize, so no reason to spend a second call on it.

## Step 2: summarize & format

### Request shape (conceptual)

```python
response = client.messages.create(
    model=SUMMARY_MODEL_NAME,   # Haiku 4.5
    system=SKILL_PROMPT,        # contents of SKILL.md
    tools=[],                   # never attached here
    messages=[{"role": "user", "content": build_summarize_prompt(candidates_or_text)}],
)
```

The user prompt is either the step 1 `candidates` list (ticker mode,
serialized as JSON and embedded directly, with an instruction to carry
`headline`/`source`/`date` through unchanged and write a fresh
`plain_summary` from each `raw_content`), or the user's pasted text
(text mode) — see [01-architecture.md](01-architecture.md).

Since no tool is attached, the response is always a single text block:
the final `items` JSON, per [04-api-schema.md](04-api-schema.md).

## `--debug`

When `cli.py` is run with `--debug`, it logs each API call's raw content
blocks as that call completes — labeled by step, so the two models' output
is never ambiguous:

```
----- DEBUG: STEP 1: Search & Triage (Sonnet 5) -----
[search query] 'AAPL stock news August 2026'
  [result] Apple Q3 earnings report -- reuters.com/...
[text] {"candidates": [...]}
----- END DEBUG -----

----- DEBUG: STEP 2: Summarize & Format (Haiku 4.5) -----
[text] {"items": [...]}
----- END DEBUG -----
```

For step 1 this is the only way to actually see what "the model searched
the web" meant in a given run, instead of trusting the summary is grounded
in something real. It's never required for normal operation and never
parsed or acted on — just printed. Debug output must never include the
API key or any request headers, only response content.

## Failure modes to expect

- Step 1 may find nothing relevant for an obscure or invalid ticker. Per
  SEARCH_TRIAGE.md, the correct response is an empty `candidates` list,
  not a fabricated result — `engine.py` treats that as a valid, successful
  outcome (empty `items`), not an error.
- Search results can be noisy (paywalled snippets, unrelated companies
  with similar names). Sonnet is responsible for judging relevance and
  recency per its system prompt; the app doesn't second-guess which
  search results were "real" beyond the schema/safety/recency checks
  already in the pipeline (Rules 1, 2, 4 in [05-evals.md](05-evals.md)).
- Either step can fail independently (bad JSON, API error). Errors name
  which step failed (`"Search/triage API call failed: ..."` vs.
  `"Summarize/format API call failed: ..."`) so a failure is traceable to
  a specific model/role, not just "the API call failed" — see
  [01-architecture.md](01-architecture.md).
