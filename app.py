"""
FastAPI wrapper around the Phase 1+2 engine.

Exposes POST /summarize over HTTP and serves the static frontend from
static/. All the actual logic (API calls, JSON parsing, safety/recency
filters, glossary injection) lives in engine.py -- this file only
translates HTTP <-> engine.summarize(), the same way cli.py translates
argv <-> engine.summarize(). Neither front end duplicates the pipeline;
see docs/01-architecture.md.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

import engine

load_dotenv()  # populates ANTHROPIC_API_KEY (and friends) from .env, if present

app = FastAPI(title="stockwAItch", description="Financial news summarizer API")

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class SummarizeRequest(BaseModel):
    query: str


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """
    FastAPI's default error body is {"detail": ...}; the contract in
    docs/04-api-schema.md is {"error": ...}, so every error response
    (ours and FastAPI's own, e.g. a malformed request body) goes through
    this one shape instead of leaking a framework-specific key name.
    """
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """
    A malformed request body (e.g. no "query" field) raises this instead
    of HTTPException -- FastAPI/Pydantic's own validation path, separate
    from the one above. Without this handler it would leak FastAPI's
    default {"detail": [...]} shape (a list of field-level error objects)
    instead of the documented {"error": ...} contract.
    """
    first = exc.errors()[0]
    field = ".".join(str(p) for p in first["loc"] if p != "body")
    return JSONResponse(status_code=422, content={"error": f"Invalid request: {field} — {first['msg']}"})


@app.post("/summarize")
def summarize(request: SummarizeRequest) -> dict:
    """
    Accepts a stock ticker or pasted article text, returns the same JSON
    structure cli.py prints -- see docs/04-api-schema.md for the schema
    and the status-code table this follows.
    """
    query = request.query.strip()
    if not query:
        raise StarletteHTTPException(status_code=400, detail="Query is empty.")

    try:
        result = engine.summarize(query)
    except engine.APICallError as exc:
        raise StarletteHTTPException(status_code=502, detail=str(exc)) from exc
    except engine.ResponseParseError as exc:
        raise StarletteHTTPException(status_code=500, detail=str(exc)) from exc
    except engine.EngineError as exc:
        # Anything else (missing API key, missing prompt file, ...) is a
        # server-side misconfiguration, not the caller's fault.
        raise StarletteHTTPException(status_code=500, detail=str(exc)) from exc

    return result.to_dict()


# Registered last: everything not matched above (in particular "/") falls
# through to the static frontend. html=True serves static/index.html for
# the root path, so no separate route is needed for it.
app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
