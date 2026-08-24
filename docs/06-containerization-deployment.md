# 06 — Containerization & deployment

## Deployment stance: there isn't one

This ships as a container image that runs on the user's own machine via
`docker compose up`. There is no cloud target, no CI/CD, no hosting
instructions, anywhere in this project, by design — see
[00-overview.md](00-overview.md). "Deployment" here means "packaged
reliably enough to run the same way every time," not "reachable on the
internet."

## Dockerfile pattern

- **Base image:** `python:3.11-slim`. Not `-alpine` — `sentence-transformers`
  pulls in `torch`, and building torch's dependencies against musl libc
  (Alpine) is a well-known source of pain; `slim` (Debian-based) avoids it
  for a modest size cost.
- **CPU-only torch:** installed explicitly from PyTorch's CPU wheel index
  rather than the default index, which pulls CUDA libraries the container
  will never use:
  ```dockerfile
  RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
  RUN pip install --no-cache-dir -r requirements.txt
  ```
  (torch installed first, separately, so `requirements.txt` doesn't need a
  `--index-url` line mixed into it — keeps the requirements file portable.)
- **Layer ordering:** copy `requirements.txt` and install dependencies
  *before* copying application code, so a code change doesn't invalidate
  the dependency-install layer cache.
- **No secrets baked in.** No `ARG` for the API key, no `COPY .env`, no
  `ENV ANTHROPIC_API_KEY=...` with a real value anywhere in the Dockerfile.
  The key is supplied only at container *run* time (see below). If a key
  ever ends up in an image layer, it's recoverable from that layer forever
  even after being "removed" in a later layer — so it must never be written
  to a layer in the first place.
- **Embedding model + glossary cache, both baked in at build time:** the
  Dockerfile runs `python -c "import glossary; glossary._ensure_loaded()"`
  as a build step. This does two things at once: downloads
  `all-MiniLM-L6-v2` (which `sentence-transformers` would otherwise fetch
  on first use), and uses it to embed the glossary, writing
  `glossary_embeddings.npy` / `glossary_terms.json` straight into the
  image. Needs no `ANTHROPIC_API_KEY` — `glossary.py` never touches the
  Anthropic API — so it's safe to run at build time with no secrets
  present at all. The payoff: the container's first real request doesn't
  pay either cost, and the container works even with no network access at
  runtime.
- **Runtime user:** run as a non-root user, not `root` — standard container
  hygiene, cheap to do, no reason to skip it.

## docker-compose.yml

- One service, `app`, built from the local `Dockerfile`.
- `env_file: .env` — this is how `ANTHROPIC_API_KEY` reaches the container
  at runtime. `.env` is never copied into the image (see `.gitignore`
  below); compose reads it from the host at `up` time only.
- Port mapping: container's FastAPI port (8000) published to the host, e.g.
  `8000:8000`.
- No volume mount for the glossary embeddings cache. The original plan
  here was an optional mount so the cache would survive `down`/`up`
  cycles — moot once the Dockerfile started building the cache *into the
  image itself* at build time (see below): the cache already persists
  across restarts as part of the image, with no volume needed. It only
  gets rebuilt when the image itself is rebuilt, which is exactly when it
  should be (e.g. `financial-glossary.md` changed).

## `.gitignore`

Must exclude, at minimum:
```
.env
__pycache__/
*.pyc
.venv/
glossary_embeddings.npy
glossary_terms.json
.DS_Store
```

`.env.example` (from Phase 1) is committed and documents the required
variable names with placeholder values; the real `.env` never is.

## Required environment variables

| Variable              | Required | Notes                                                    |
|------------------------|:--------:|-------------------------------------------------------------|
| `ANTHROPIC_API_KEY`     | Yes       | User-supplied. Never has a default, never committed.       |

## Running it

```bash
cp .env.example .env        # fill in ANTHROPIC_API_KEY
docker compose up --build
```

Then open `http://localhost:8000`. Full instructions (with the exact
command and env var table above) also live in the README, per the Phase 4
deliverables.
