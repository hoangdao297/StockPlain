"""
RAG glossary lookup.

Embeds financial jargon definitions from
skills/financial-news-summarizer/references/financial-glossary.md and
matches them against generated summary text using plain numpy cosine
similarity -- no vector database. See docs/02-rag.md for the full
mechanics and rationale.

engine.py imports this module (one direction only); this module
deliberately never imports engine.py, so GlossaryEntry -- the shape a
matched definition takes -- is defined here rather than there. That keeps
this module fully standalone and avoids a circular import.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent
GLOSSARY_PATH = (
    _PROJECT_ROOT / "skills" / "financial-news-summarizer"
    / "references" / "financial-glossary.md"
)

# Cached at the project root -- see docs/06-containerization-deployment.md's
# .gitignore, which already excludes these (they're regenerated from
# GLOSSARY_PATH, never hand-edited).
EMBEDDINGS_CACHE_PATH = _PROJECT_ROOT / "glossary_embeddings.npy"
TERMS_CACHE_PATH = _PROJECT_ROOT / "glossary_terms.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# How semantically close a candidate phrase must be to a glossary entry
# to count as a match, for anything that didn't already exact-match a
# term (see find_jargon()). Empirically tuned: single common words that
# are also finance-adjacent -- "analyst" alone, with no other context --
# scored 0.59 against "analyst rating", *above* some genuine matches like
# EPS (0.575). No single threshold cleanly separates every true match
# from every false one; 0.65 sits above that "analyst" false-positive
# while still catching real multi-word/symbol jargon (market cap 0.76,
# dividend yield 0.81, short interest 0.71, buyback 0.66, price target
# 0.66). The exact-match pass in find_jargon() covers most of what this
# threshold would otherwise miss -- see docs/02-rag.md step 5.
SIMILARITY_THRESHOLD = 0.65

# Candidate phrases are 1..MAX_NGRAM_SIZE-word windows over the summary
# text. See docs/02-rag.md step 2.
MAX_NGRAM_SIZE = 3


@dataclass
class GlossaryEntry:
    term: str
    definition: str


# ---------------------------------------------------------------------------
# Lazy singletons -- the embedding model and the glossary's own
# embeddings are expensive to load/compute, so they're loaded once on
# first use and reused for the rest of the process, not per call.
# ---------------------------------------------------------------------------

_model: SentenceTransformer | None = None
_glossary_entries: list[dict[str, str]] | None = None
_glossary_embeddings: np.ndarray | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


# ---------------------------------------------------------------------------
# Parsing the glossary markdown file
# ---------------------------------------------------------------------------

_HEADER_SPLIT_RE = re.compile(r"(?m)^## ")


def _parse_glossary_markdown(text: str) -> list[dict[str, str]]:
    """
    Splits the glossary file on '## ' headers into {"term", "definition"}
    entries. See financial-glossary.md's own header comment -- keep that
    format when editing it, this parser depends on it.
    """
    sections = _HEADER_SPLIT_RE.split(text)
    entries = []
    for section in sections[1:]:  # sections[0] is the intro text before the first header
        term, _, rest = section.partition("\n")
        definition = rest.strip()
        if term.strip() and definition:
            entries.append({"term": term.strip(), "definition": definition})
    return entries


def _file_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Loading/building the glossary embeddings, with an on-disk cache keyed
# by a hash of the source file -- see docs/02-rag.md step 1.
# ---------------------------------------------------------------------------

def _load_or_build_glossary() -> tuple[list[dict[str, str]], np.ndarray]:
    if not GLOSSARY_PATH.exists():
        raise FileNotFoundError(f"Glossary file not found at {GLOSSARY_PATH}")

    source_text = GLOSSARY_PATH.read_text(encoding="utf-8")
    current_hash = _file_hash(source_text)

    if TERMS_CACHE_PATH.exists() and EMBEDDINGS_CACHE_PATH.exists():
        cached = json.loads(TERMS_CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("source_hash") == current_hash:
            return cached["entries"], np.load(EMBEDDINGS_CACHE_PATH)

    entries = _parse_glossary_markdown(source_text)
    if not entries:
        raise ValueError(f"No glossary terms found in {GLOSSARY_PATH}")

    # Embed "term: definition" together, not just the bare term -- gives
    # the model more semantic signal to match a paraphrased candidate
    # ("price-to-earnings ratio") against the right entry ("P/E ratio").
    texts_to_embed = [f'{e["term"]}: {e["definition"]}' for e in entries]
    embeddings = _get_model().encode(texts_to_embed, convert_to_numpy=True)

    np.save(EMBEDDINGS_CACHE_PATH, embeddings)
    TERMS_CACHE_PATH.write_text(
        json.dumps({"source_hash": current_hash, "entries": entries}, indent=2),
        encoding="utf-8",
    )
    return entries, embeddings


def _ensure_loaded() -> None:
    global _glossary_entries, _glossary_embeddings
    if _glossary_entries is None or _glossary_embeddings is None:
        _glossary_entries, _glossary_embeddings = _load_or_build_glossary()


# ---------------------------------------------------------------------------
# Cosine similarity -- the actual RAG mechanics. See docs/02-rag.md step 4.
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two 1D vectors: the dot product divided by
    the product of their magnitudes -- i.e. how aligned their directions
    are, ignoring magnitude. Range is -1..1; for sentence embeddings in
    practice it's ~0..1, where 1 means "same meaning."

    This scalar version is the one to read to understand what's actually
    being computed; find_jargon() below uses the vectorized form for
    speed, which is the same formula applied to a whole matrix at once.
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _batch_cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Vectorized form of cosine_similarity(): `query` against every row of `matrix` at once."""
    query_norm = np.linalg.norm(query)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    return (matrix @ query) / (matrix_norms * query_norm)


# ---------------------------------------------------------------------------
# Candidate extraction -- deliberately simple. See docs/02-rag.md step 2.
# ---------------------------------------------------------------------------

# Includes "/" as an inner character so jargon like "P/E" tokenizes as one
# word instead of splitting into "P" and "E" -- without this, "P/E" can
# never form as a candidate phrase at all, so it could never match "P/E
# ratio" in the glossary no matter how good the embedding model is.
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z/\-]*")


def _candidate_phrases(text: str, max_n: int = MAX_NGRAM_SIZE) -> list[str]:
    """Extracts 1..max_n word n-grams from `text` as jargon candidates."""
    words = _WORD_RE.findall(text)
    phrases = []
    for n in range(1, max_n + 1):
        for i in range(len(words) - n + 1):
            phrases.append(" ".join(words[i:i + n]))
    return phrases


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_jargon(text: str) -> list[dict[str, str]]:
    """
    Scans `text` for candidate phrases that match a glossary entry,
    returning de-duplicated {"term", "definition"} matches. Two passes:

    1. Exact match (case-insensitive) against a glossary term string.
       This isn't a fallback for the embedding step -- it runs first and
       is checked separately, because it catches the single most common
       real case (the model uses a term verbatim, e.g. "P/E ratio" or
       "guidance") with zero ambiguity. Testing found that short/
       abbreviated terms can score surprisingly low against their own
       term+definition embedding (a bare "P/E" scores ~0.36 against "P/E
       ratio: Price-to-earnings ratio...", well below anything usable as
       a threshold), because the definition text dilutes the embedding's
       signal for short candidates. An exact match sidesteps that
       entirely.
    2. Semantic similarity (cosine similarity >= SIMILARITY_THRESHOLD)
       for anything not spelled out verbatim -- catches paraphrases and
       distinctive multi-word jargon used in context ("short interest,"
       "stock buyback"). A short, common-word abbreviation used bare and
       out of context ("a P/E of 28," with no "ratio") is the one
       realistic case this pass reliably misses at the threshold chosen
       here -- see docs/02-rag.md step 5 for the false-positive testing
       that drove that choice, and why exact match (pass 1) is what
       actually covers "P/E ratio" in practice, not this pass.
    """
    _ensure_loaded()

    candidates = _candidate_phrases(text)
    if not candidates:
        return []

    matches: dict[str, str] = {}  # term -> definition, de-duplicated by term
    term_lookup = {e["term"].lower(): e for e in _glossary_entries}

    remaining = []
    for candidate in candidates:
        entry = term_lookup.get(candidate.lower())
        if entry:
            matches[entry["term"]] = entry["definition"]
        else:
            remaining.append(candidate)

    if remaining:
        candidate_embeddings = _get_model().encode(remaining, convert_to_numpy=True)
        for candidate_embedding in candidate_embeddings:
            similarities = _batch_cosine_similarity(candidate_embedding, _glossary_embeddings)
            best_index = int(np.argmax(similarities))
            if similarities[best_index] >= SIMILARITY_THRESHOLD:
                entry = _glossary_entries[best_index]
                matches[entry["term"]] = entry["definition"]

    return [{"term": term, "definition": definition} for term, definition in matches.items()]


def inject_definitions(item: Any) -> None:
    """
    Mutates `item.glossary` in place with jargon matches found in
    `item.plain_summary`. Called by engine.py after the safety/recency
    filters -- see docs/01-architecture.md pipeline step 5.

    Doesn't rewrite `plain_summary` itself; the caller (CLI/frontend)
    displays glossary entries separately, alongside the summary, rather
    than having this function silently edit the model's sentence.

    `item` is duck-typed (a readable `.plain_summary`, a writable
    `.glossary`) rather than typed as engine.NewsItem specifically, so
    this module never has to import engine.py.
    """
    matches = find_jargon(item.plain_summary)
    item.glossary = [GlossaryEntry(term=m["term"], definition=m["definition"]) for m in matches]
