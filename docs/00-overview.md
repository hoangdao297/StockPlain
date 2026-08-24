# 00 — Overview

## What this is

stockwAItch is a learning project: a financial news summarizer that takes a
stock ticker (e.g. `AAPL`) or a pasted block of article text and returns
short, plain-language, factual summaries of relevant news items — with no
predictions, no buy/sell/hold language, and jargon defined via a small
retrieval-augmented lookup instead of left to the model's memory.

The point of building it is to learn three things hands-on, in order:

1. **Tool use** — letting Claude call a real tool (Anthropic's hosted
   `web_search`) mid-conversation and use the results.
2. **RAG** — retrieval-augmented generation, built from scratch with numpy
   so the mechanics (embed, compare, retrieve, inject) are visible rather
   than hidden behind a vector database SDK.
3. **Deployment patterns** — wrapping a CLI tool in an HTTP API and shipping
   it as a container, without actually hosting it anywhere.

## What this is NOT

- **Not investment advice.** The system never predicts price movement and
  never recommends buying, selling, or holding anything. This is enforced
  in the system prompt *and* checked in code — the model is never trusted
  alone on this rule (see [05-evals.md](05-evals.md)).
- **Not fine-tuned.** Everything is prompting + retrieval on a stock model.
  No training, anywhere, in any phase.
- **Not hosted.** There is no cloud deployment target. The container runs
  locally via `docker compose up`, using an API key the user supplies
  themselves via `.env`. See [06-containerization-deployment.md](06-containerization-deployment.md).
- **Not for production traffic.** Single user, local machine, learning
  context. No auth, no rate limiting, no multi-tenancy.

## Tech stack

| Concern              | Choice                                                     |
|-----------------------|--------------------------------------------------------------|
| Language               | Python 3.11+                                                  |
| LLM (search & triage)  | Claude Sonnet 5, via the Anthropic Messages API               |
| LLM (summarize & format)| Claude Haiku 4.5, via the Anthropic Messages API             |
| Search                 | Anthropic's hosted `web_search` tool (no separate search API), attached only to the search/triage call |
| RAG embeddings         | `sentence-transformers` (`all-MiniLM-L6-v2`, local, CPU)     |
| RAG retrieval          | Plain numpy cosine similarity — **no vector database**       |
| Web framework (Phase 3)| FastAPI                                                       |
| Frontend (Phase 3)     | Static HTML/JS, no framework                                  |
| Packaging (Phase 4)    | Docker + docker-compose                                       |

## Build order

The project is built in four phases, each one runnable and testable on its
own before the next starts:

1. **CLI engine** — the core summarization pipeline, driven from the
   terminal.
2. **RAG glossary** — jargon detection/definition-injection, plus a
   rule-based eval harness.
3. **FastAPI wrapper** — the same engine behind an HTTP endpoint, with a
   minimal frontend.
4. **Containerization** — Dockerfile + compose, no secrets baked in.

See [01-architecture.md](01-architecture.md) for how the modules relate to
each other across phases.

## Guiding principles

- **Clarity over cleverness.** This code is meant to be read, not just run.
  Every non-obvious decision gets a comment explaining *why*.
- **One core, multiple front ends.** The CLI and the API both call the same
  underlying engine function. Logic is never duplicated between them.
- **Fail loud.** Parse errors, API errors, and validation failures produce
  clear messages. Nothing fails silently or falls back to guessing.
- **Safety rules live in code, not just the prompt.** A prompt instruction
  is a request; a code check is a guarantee. Anything safety-critical
  (no predictions, valid schema) is enforced both places.
