# stockwAItch

A financial news summarizer, built as a hands-on learning project for tool
use, RAG, and deployment patterns. Takes a stock ticker or pasted article
text and returns short, plain-language, factual news summaries — no
predictions, no investment advice. See [docs/00-overview.md](docs/00-overview.md)
for the full design rationale and [docs/](docs/) for how each part works.

This project is built in four phases; this README grows a section per
phase as each one lands. All four are now built: CLI engine, RAG
glossary, FastAPI + web frontend, and containerization.

## Requirements

- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com/)

Ticker queries run two API calls under the hood: Claude **Sonnet 5**
searches the web and triages results down to genuinely relevant, recent
news; Claude **Haiku 4.5** then writes the final compliant summary from
that material (no search tool, cheaper, repeatable). Text-mode queries
only use Haiku 4.5. See [docs/03-tool-use.md](docs/03-tool-use.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then open `.env` and paste in your `ANTHROPIC_API_KEY`.

## Usage

```bash
# Ticker mode -- searches the web for recent news, then summarizes it
python cli.py AAPL

# Text mode -- summarizes the text directly, no search
python cli.py "Apple reported quarterly earnings today, with services revenue up 12% year over year..."

# --debug logs each step's raw activity (search queries/results, then
# the formatting call) before the final summary is printed
python cli.py AAPL --debug
```

Output is a numbered list of news items to the terminal: headline, source,
date, a plain-language summary, and (as of Phase 2) any jargon terms found
in that summary with their real definitions, retrieved from
[the glossary](skills/financial-news-summarizer/references/financial-glossary.md)
rather than left to the model to define from memory — see
[docs/02-rag.md](docs/02-rag.md). If a ticker has no genuinely recent
news, or if the safety/recency filters had to drop something the model
produced, that's reported too rather than silently disappearing — see
[docs/05-evals.md](docs/05-evals.md).

## Web UI

The same engine, behind a `POST /summarize` endpoint and a small
frontend — no separate setup beyond what's already above:

```bash
uvicorn app:app --reload
```

Then open `http://localhost:8000`. Typing a ticker or pasting text and
clicking Summarize has the identical cost profile as the equivalent
`cli.py` call — ticker mode is still two API calls (search/triage, then
summarize/format), text mode is still one. Ticker queries can take
10–30 seconds (a live web search plus a second model call), and the page
doesn't yet show per-step progress while that's happening — see
[docs/03-tool-use.md](docs/03-tool-use.md).

## Evaluating against the golden set

`eval_golden_set.py` runs ~15 hardcoded test inputs through the real,
live pipeline and checks each result against the rule-based criteria in
[docs/05-evals.md](docs/05-evals.md) — no prediction/advice language,
valid schema, meaningfully shorter than source, and (ticker mode) within
the 5-day recency window:

```bash
python eval_golden_set.py
```

Unlike `test_offline.py`, this hits the real Anthropic API on purpose (to
catch real regressions in real model behavior) and needs a working
`ANTHROPIC_API_KEY` — small real usage cost, same billing prerequisite as
`cli.py`.

## Testing without a working API key

`test_offline.py` runs the full pipeline (both ticker and text mode)
against hardcoded, canned responses instead of the real Anthropic API —
useful if you haven't set up billing yet, or just want a free, instant way
to check the pipeline logic itself:

```bash
python test_offline.py
```

No `ANTHROPIC_API_KEY` or network access needed. It exercises the real
`cli.py` output formatting and prompt-building logic, and its fixtures
include a stale item and an item with advice language on purpose, to
prove the code-side Rule 4 (recency) and Rule 1 (advice language) filters
from [docs/05-evals.md](docs/05-evals.md) actually catch a slip-up rather
than just trusting a well-behaved model. Edit the `FAKE_*` dicts in that
file to try other scenarios.

## Running it in Docker

No local Python setup needed beyond Docker itself — the image builds its
own environment, including pre-downloading the embedding model and
pre-building the glossary cache at build time (see
[docs/06-containerization-deployment.md](docs/06-containerization-deployment.md)).

```bash
cp .env.example .env        # fill in ANTHROPIC_API_KEY, if you haven't already
docker compose up --build
```

Then open `http://localhost:8000` — same web UI as above. `.env` is read
by `docker compose` at startup and never baked into the image; nothing
in the container depends on network access beyond reaching the Anthropic
API for actual requests.

| Variable            | Required | Notes                                  |
|----------------------|:--------:|-------------------------------------------|
| `ANTHROPIC_API_KEY`   | Yes       | User-supplied. Never has a default, never committed. |

There's no cloud deployment target here, by design — this packages the
app to run reliably and identically anywhere Docker runs, not to be
reachable over the internet. See
[docs/00-overview.md](docs/00-overview.md).

## Known limitations

- Jargon matching isn't perfect: it reliably catches a term used verbatim
  ("P/E ratio," "guidance") or in context ("a P/E of 28"), but a bare
  abbreviation with no surrounding words may not always be caught. This
  is a deliberate precision-over-recall trade-off found through testing,
  not an oversight — see [docs/02-rag.md](docs/02-rag.md) step 5 for the
  full story (including a real false positive that shaped the threshold).
- The web UI shows no per-step progress on a slow ticker query — just a
  spinner, no indication of whether it's still working or stuck. Nothing
  currently distinguishes those two states from the browser side.
- No auth, no rate limiting — appropriate for a single local user, not
  for exposing this beyond your own machine.
