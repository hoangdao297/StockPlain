# 04 — Output schema & API contract

## Canonical result shape

This is what `engine.summarize()` returns internally, what the CLI
pretty-prints, and what `POST /summarize` serializes as its response body.
One schema, three consumers — see [01-architecture.md](01-architecture.md).

```json
{
  "query": "AAPL",
  "query_type": "ticker",
  "generated_at": "2026-08-20T14:32:00Z",
  "items": [
    {
      "headline": "Apple reports Q3 services revenue growth",
      "source": "Reuters",
      "date": "2026-08-18",
      "plain_summary": "Apple's services division grew revenue year over year, driven by subscription growth. Hardware sales were roughly flat.",
      "glossary": [
        {
          "term": "services revenue",
          "definition": "Revenue from software, subscriptions, and services (e.g. App Store, iCloud), as opposed to physical product sales."
        }
      ]
    }
  ],
  "warnings": []
}
```

### Field notes

- `query_type` is `"ticker"` or `"text"` — set by `engine.py` based on which
  input mode was used (see [03-tool-use.md](03-tool-use.md)), not something
  the model reports about itself.
- `items` is a list and **may be empty** — that's a valid, successful
  result (e.g. no news found for the ticker), not an error.
- `glossary` is `[]` when no jargon was detected in that item's summary —
  always present as a key, never omitted, so consumers don't need an
  existence check.
- `warnings` carries non-fatal notes for items that were generated but
  dropped by a code-side check in [05-evals.md](05-evals.md): either the
  safety filter (contained prediction/advice language) or, for ticker
  queries, the recency filter (older than the 5-day window). Examples:
  `["1 item dropped: contained investment-advice language"]` or
  `["1 item dropped: older than 5-day recency window"]`. This list is how
  "the model tried to break a rule and code caught it" becomes visible
  instead of silently disappearing.
- `date` is `YYYY-MM-DD`. `generated_at` is a full ISO 8601 timestamp (when
  *this summary* was produced, not the article date).

### Required per-item keys

Every object in `items` must have all of: `headline`, `source`, `date`,
`plain_summary`, `glossary`. None may be empty strings (empty `glossary`
list is fine; empty `headline` string is not). This is exactly what
`eval_golden_set.py`'s schema check verifies — see
[05-evals.md](05-evals.md).

## What the model actually outputs

The model itself only produces `query`'s worth of context plus the `items`
array contents (`headline`, `source`, `date`, `plain_summary` — no
`glossary` key, since that's injected after generation, not generated).
`engine.py` is responsible for wrapping that into the full envelope above
(`query`, `query_type`, `generated_at`, and later `warnings`,`glossary`).
So the JSON contract given to the model in SKILL.md is narrower than the
one described here — see
[SKILL.md](../skills/financial-news-summarizer/SKILL.md) for exactly what
the model is asked to produce.

## FastAPI contract (Phase 3)

**`POST /summarize`**

Request body:
```json
{ "query": "AAPL" }
```
or
```json
{ "query": "<pasted article text>" }
```

`query_type` is not part of the request — `app.py` infers it the same way
`cli.py` does (see [03-tool-use.md](03-tool-use.md): does it look like a
ticker or is it a longer block of text). No separate mode flag to keep the
frontend trivial (one textbox).

Response body (success): the canonical shape above, HTTP 200.

Response body (error):
```json
{ "error": "human-readable message" }
```

| Status | Meaning                                                          |
|--------|-------------------------------------------------------------------|
| 400    | Empty/invalid query (e.g. blank input)                            |
| 422    | Malformed request body (e.g. no `query` field at all) — FastAPI's own request validation, reshaped into the same `{"error": ...}` body as everything else |
| 502    | Anthropic API call failed (network, auth, rate limit, etc.)       |
| 500    | Model response couldn't be parsed as valid JSON per this schema, or another server-side issue (e.g. missing `ANTHROPIC_API_KEY`) |

Errors are never swallowed into a 200 with an empty `items` list — an empty
`items` list means "the model legitimately found nothing," which is
different from "something broke," and callers need to be able to tell them
apart.
