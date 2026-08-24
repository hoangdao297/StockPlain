# 01 — Architecture

## Core idea: one engine, multiple front ends

The summarization pipeline is written once, in a module with no CLI or HTTP
concerns baked in. `cli.py` (Phase 1) and `app.py` (Phase 3) are both thin
wrappers that call the same function and format the same result differently.
Nothing about "how you invoke this" is allowed to leak into "what this does."

```
                     ┌────────────────────┐
                     │      engine.py       │
                     │  summarize(query)     │
                     │  -> SummaryResult      │
                     └─────────┬──────────┘
                               │
                 ┌─────────────┼─────────────┐
                 │                             │
           cli.py (Phase 1)              app.py (Phase 3)
        argparse, pretty-print        FastAPI POST /summarize
```

## Modules

| File                    | Introduced | Responsibility                                                                 |
|--------------------------|------------|----------------------------------------------------------------------------------|
| `engine.py`               | Phase 1     | Core pipeline: runs the search/triage and summarize/format calls, parses + validates the final JSON. |
| `cli.py`                  | Phase 1     | Argument parsing, calls `engine.summarize()`, pretty-prints to terminal.        |
| `glossary.py`             | Phase 2     | Embeds glossary terms, detects jargon in a summary, injects definitions.        |
| `eval_golden_set.py`      | Phase 2     | Standalone script: runs fixed test inputs through the engine, checks rules.     |
| `app.py`                  | Phase 3     | FastAPI app exposing `POST /summarize`, imports `engine` and `glossary`.        |
| `static/index.html`       | Phase 3     | Minimal frontend: one input, one button, renders result cards.                  |
| `Dockerfile` / `compose`  | Phase 4     | Packages the above; no logic lives here.                                        |

`engine.py` is the only module that talks to the Anthropic API. `glossary.py`
is the only module that does embedding/retrieval math. Neither `cli.py` nor
`app.py` reimplements either — they just call and format.

## Pipeline, step by step

1. **Input.** Caller provides either a ticker string (e.g. `"AAPL"`) or a
   block of raw text. `engine.summarize()` takes both through one signature
   and picks a mode based on which was given — see
   [03-tool-use.md](03-tool-use.md).
2. **Model call(s) — two different models for two different jobs:**
   - **Ticker mode:** first, a search/triage call to **Sonnet 5** with the
     `web_search` tool attached, using the system prompt from
     `skills/financial-news-summarizer/SEARCH_TRIAGE.md`. This finds
     genuinely relevant, recent items and extracts raw facts as
     `candidates` — it does not write the final summary. Then, a
     summarize/format call to **Haiku 4.5** (no tool), using the system
     prompt from `skills/financial-news-summarizer/SKILL.md`, which turns
     those candidates into the final `items` JSON. If step one finds no
     candidates, step two is skipped entirely — there's nothing to
     summarize.
   - **Text mode:** a single summarize/format call to **Haiku 4.5**, same
     system prompt, working directly from the pasted text.
   - Both system prompts are loaded from disk at startup, not copy-pasted
     into the code — see those files for why each lives where it does.
     The split exists because "find and judge relevance" is a harder,
     once-per-query job worth the stronger/more expensive model, while
     "write a compliant summary from material you're already given" is a
     repeatable formatting task that doesn't need it. See
     [03-tool-use.md](03-tool-use.md) for the full request shapes.
3. **Response parsing.** The summarize/format call's final text block is
   expected to be raw JSON. Markdown fences are stripped defensively
   before parsing (the prompt asks for raw JSON, but code never trusts
   that alone). A parse failure raises a clear, specific exception, naming
   which step it came from — it never falls back to guessing or returns a
   partial/empty result silently. See [04-api-schema.md](04-api-schema.md)
   for the exact shape.
4. **Safety and recency checks (code, not just prompt).** Every
   `plain_summary` is run through the prediction/advice-language filter
   from [05-evals.md](05-evals.md) (Rule 1), and every ticker-mode item is
   checked against the 5-day recency window (Rule 4), before the result is
   returned. Both are cases of logic deliberately duplicated between the
   prompt and the code — the prompt is a request, the code is the
   guarantee. An item failing either check is dropped and noted in
   `warnings`, never silently passed through.
5. **Glossary injection (Phase 2 onward).** Each item's `plain_summary` is
   scanned for jargon against the glossary; matched terms get their
   definitions attached. See [02-rag.md](02-rag.md).
6. **Output.** `engine.summarize()` returns a plain Python object (dict or
   dataclass — decided in Phase 1) matching the schema in
   [04-api-schema.md](04-api-schema.md). `cli.py` pretty-prints it; `app.py`
   serializes it straight to JSON.

## Configuration

- `ANTHROPIC_API_KEY` is read from the environment (populated from `.env`
  via `python-dotenv` in local/dev use, or passed directly as a container
  env var in Phase 4). It is never hardcoded and never logged, including in
  `--debug` output. Both models authenticate with this same key.
- `ANTHROPIC_SEARCH_MODEL` / `ANTHROPIC_SUMMARY_MODEL` (optional, default
  to Sonnet 5 / Haiku 4.5 respectively) let either model be swapped
  without a code change — see [03-tool-use.md](03-tool-use.md).
- Any further runtime config (similarity threshold, etc.) should follow
  the same pattern: an environment variable with a sensible default, not a
  hidden constant buried in a function.

## Error handling philosophy

- API errors (network, auth, rate limit) propagate as clear, specific
  exceptions with the underlying cause visible — never caught-and-ignored.
- JSON parse failures on the model's output are treated as bugs to surface,
  not edge cases to paper over: print what was actually received (in
  `--debug`) and exit non-zero, rather than returning an empty summary list.
- The safety filter (no prediction language) is a hard gate: an item that
  fails it is dropped from the result and a warning is surfaced, never
  silently passed through.
