# See docs/06-containerization-deployment.md for the full rationale
# behind every decision in this file.

# slim, not alpine -- sentence-transformers pulls in torch, and building
# torch's dependencies against musl libc (Alpine) is a well-known source
# of pain. slim is Debian-based and avoids it, for a modest size cost.
FROM python:3.11-slim

WORKDIR /app

# CPU-only torch, installed explicitly from PyTorch's own CPU wheel index
# and *before* requirements.txt -- the default PyPI index would otherwise
# pull CUDA libraries this container will never use. Once a compatible
# torch is already installed, sentence-transformers' own torch dependency
# (declared in requirements.txt) is satisfied without pip reinstalling it
# from the default index.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies installed before application code is copied in, so editing
# a .py file doesn't invalidate this (slow) layer on the next build.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download the embedding model and pre-build the glossary's cached
# embeddings at build time, not on first request -- see docs/06 and
# docs/02-rag.md. This needs no ANTHROPIC_API_KEY (glossary.py never
# touches the Anthropic API), so it's safe to run without one. Running
# it now means the container's first real request doesn't pay this cost,
# and the container works even if it later starts with no network access.
RUN python -c "import glossary; glossary._ensure_loaded()"

# Non-root user for the actual running process -- cheap, standard
# container hygiene. The RUN steps above still execute as root (needed to
# write into /app during the build); this only affects the final image.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# --host 0.0.0.0 is required, not optional: uvicorn's default (127.0.0.1)
# only accepts connections from inside the container itself, which would
# make the docker-compose port mapping silently useless.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
