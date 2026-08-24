# 02 — RAG glossary

## Why this exists

Left alone, the model will define jargon ("P/E ratio", "short interest",
"basis points") from its own memory when it shows up in a summary. That's
plausible-sounding but ungrounded — no source backs the definition, and it
can drift or be subtly wrong. Instead: **the model never defines jargon
itself.** The system prompt tells it not to. Code detects jargon in the
generated summary, retrieves the real definition from a maintained glossary
file, and attaches it. This is retrieval-augmented generation in its most
literal form — retrieve, then augment — built without a vector database so
the mechanics stay visible.

## Why no vector database

A vector DB (Pinecone, Chroma, pgvector, ...) solves a scale problem: fast
approximate search over millions of embeddings. The glossary here has on the
order of 30–40 terms. Brute-force cosine similarity over a `(40, 384)`
numpy array is microseconds — there is no scale problem to solve, and
reaching for an ANN index would hide the exact computation this project
exists to learn. Plain numpy, done explicitly, teaches more.

## Source of truth

`skills/financial-news-summarizer/references/financial-glossary.md` — a
markdown file, one section per term:

```markdown
## P/E ratio
Price-to-earnings ratio: a company's share price divided by its earnings
per share. Used to compare how expensive a stock is relative to its profit.
```

`glossary.py` parses this into a list of `(term, definition)` pairs with a
simple markdown scan (split on `## ` headers) — no separate structured
format to keep in sync by hand.

## Embedding model

`sentence-transformers`, model `all-MiniLM-L6-v2`:

- Small (~80MB), runs on CPU in well under a second per batch — no GPU
  needed, which matters since this ships in a plain Docker container.
- Produces 384-dimensional sentence embeddings that capture *semantic*
  similarity, not just word overlap — genuinely useful for matching a
  paraphrase or a term used in context to its glossary entry (see the
  worked example in step 6 below).
- Downloaded once from Hugging Face on first run/build and cached; no API
  key or network call needed at inference time.
- **A real limitation found by testing, not assumed:** short/abbreviated
  terms can score surprisingly low against their own `term + definition`
  embedding — a bare "P/E" scored only ~0.36 against the "P/E ratio:
  Price-to-earnings ratio..." entry, because the longer definition text
  dilutes the embedding's signal for a two-character candidate. Semantic
  similarity alone is not a reliable way to catch every short abbreviation
  used in isolation. This is why step 6 below is a two-pass design, not
  pure embedding similarity.

## The mechanics, step by step

1. **Embed the glossary once.** At startup, embed `term + ": " + definition`
   for every glossary entry (embedding the definition too, not just the
   term, gives the model more semantic signal to match against). Cache the
   resulting `(n_terms, 384)` matrix to disk (`glossary_embeddings.npy`,
   alongside a `glossary_terms.json` of the parsed terms) so it's not
   recomputed on every single run — only when the glossary file's content
   changes (checked via a hash stored next to the cache).

2. **Extract candidate phrases from the summary.** Split each
   `plain_summary` into candidate n-grams (1–3 words) using simple
   whitespace/punctuation tokenization. This is deliberately unsophisticated
   — the semantic matching step is what does the real work, not the
   tokenizer.

3. **Embed each candidate** with the same model.

4. **Cosine similarity, by hand:**

   ```python
   def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
       # a, b are 1D vectors of the same dimensionality.
       # Cosine similarity = dot product of the vectors, divided by the
       # product of their magnitudes — i.e. how aligned their directions
       # are, ignoring magnitude. Range is -1..1; for sentence embeddings
       # in practice it's ~0..1, where 1 is "same meaning."
       return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
   ```

   Applied across the whole glossary matrix at once with `np.dot` +
   `np.linalg.norm(axis=1)` for the batched version — no loop needed once
   you see the vectorized form, but the scalar version above is what to
   read first to understand what's actually being computed.

5. **Match in two passes, not one.** Testing surfaced two problems with a
   single embedding-similarity pass: short/abbreviated terms often score
   too low to reliably clear any single threshold (see above), while
   common finance-adjacent English words can score *too high* against an
   unrelated entry -- bare "analyst" scored 0.59 against "analyst
   rating," higher than some genuine matches like "EPS" (0.575). No
   single threshold cleanly separates every true match from every false
   one, so `find_jargon()` runs:
   - **Pass 1 — exact match.** A candidate that case-insensitively equals
     a glossary term string is an unambiguous match, no embedding needed.
     This catches the single most common real case: the model uses a
     term verbatim ("P/E ratio," "guidance," "EPS").
   - **Pass 2 — semantic similarity**, for whatever didn't exact-match.
     A candidate counts as a match if its best similarity against any
     glossary entry is `>= 0.65` — empirically tuned: real jargon in
     context scored 0.66-0.81 (buyback, short interest, market cap,
     dividend yield, price target, ...), while the worst genuine
     false-positive found (bare "analyst") scored 0.59. 0.65 sits between
     them. This threshold is a real precision/recall trade-off, not a
     solved problem — it will still miss some things (a bare "P/E" used
     with no surrounding words and never spelled out as "P/E ratio"
     doesn't clear it) in exchange for not injecting an unrelated
     definition into unrelated text. Worth revisiting if real usage shows
     it's too strict or too loose either way.
   Either pass takes the single best-matching glossary entry per
   candidate, not all entries above threshold.

6. **De-duplicate and inject.** Matched terms are de-duplicated per summary
   item (a term matched three times in one summary is defined once). The
   result is attached as a `glossary` list on that item —
   `[{"term": ..., "definition": ...}]` — per the schema in
   [04-api-schema.md](04-api-schema.md). The frontend/CLI is responsible for
   *displaying* these (e.g. as a tooltip or footnote); `glossary.py` doesn't
   rewrite the summary text itself, since silently editing the model's
   sentence is a good way to introduce grammatical nonsense.

   **Worked example** (from actual testing): "Apple services revenue grew
   12% ... while the stock trades at a P/E of 28 and the company recently
   completed a stock buyback program" correctly matched `revenue`,
   `services revenue`, and `buyback` (semantic pass, real context
   windows), plus `P/E ratio` once "P/E ratio" is used instead of the
   bare abbreviation. Deliberately jargon-free sentences like "the
   company reported results that beat analyst expectations" correctly
   produced zero matches.

## Where this plugs into the pipeline

`engine.summarize()` calls `glossary.inject_definitions(item)` on each
result item after the safety filter, before returning — see
[01-architecture.md](01-architecture.md) step 5. Glossary lookup never runs
on raw model output that hasn't passed the safety check first, so effort
isn't spent glossing summaries that are about to be dropped anyway.
