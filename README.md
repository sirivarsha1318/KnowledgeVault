# KnowledgeVault — The Reading Room
A local-first research library with PDF/text ingestion, passage chunking, persistent searchable document catalog, BM25-style keyword retrieval, optional Ollama vector embeddings, hybrid ranking and evidence-cited answers.
The warm, literary interface is distinct from EvalForge and CodeSentinel.

## Start (no model required)
docker compose up --build -d
Open http://localhost:8002. Upload samples/distributed-systems.txt and ask "What does Redis do?".
The keyword fallback returns actual retrieved excerpts, not generated answers.

## Enable local AI (no paid API)
Start your local Ollama app. The existing qwen2.5-coder:1.5b chat model can be reused.
Download the embedding model:
    ollama pull nomic-embed-text
Start the AI configuration:
    docker compose -f compose.yaml -f compose.ai.yaml up --build -d
Select semantic indexing before uploading a document; select use local AI before asking.
Previously keyword-indexed documents remain keyword-only. If embeddings are unavailable, upload without semantic indexing. Generated answers require numbered citations; matching index numbers do not prove factual support. Always inspect the displayed excerpts.

## Architecture
Browser → FastAPI → PDF/TXT/MD extraction → overlapping chunks → SQLite text and optional vector storage → lexical + cosine ranking → local Ollama generation → citation index validation → source passages.
This version uses SQLite-stored vectors instead of pgvector; no PostgreSQL or LangChain dependency. It is a small local library (3000 chunks maximum), not enterprise-scale multi-user infrastructure.

## Tests
    pip install -r requirements-dev.txt
    python -m unittest discover -s tests -v
    node --check static/app.js
    python scripts/benchmark.py
12 local backend tests passed, including mocked semantic retrieval and model answers. Four synthetic keyword ranking fixtures passed. Actual Ollama inference, Docker build, and browser rendering require verification on the target machine.

## Privacy and limits
The app is bound to localhost. Document text and vectors are stored in the Docker volume; upload only non-sensitive material. Enabling local AI sends excerpts or chunks to your configured local model, not a paid cloud API. PDF extraction supports text PDFs, not scans; maximum 5 MB, 100 pages and 500 chunks per file. Citation index validation does not prove answer accuracy. No public deployment, accounts, or cross-user isolation.

## Answer quality update
Certificate-related query terms are expanded to include human-readable course and completion language, and URLs are excluded from lexical scoring. The prompt favors descriptive names over reference codes. A synthetic certificate-style ranking regression test was added, bringing the suite to 15 tests. The default AI Compose configuration now uses qwen2.5:3b for general document comprehension. Download with ollama pull qwen2.5:3b; optionally override VAULT_CHAT_MODEL=qwen2.5-coder:1.5b to reuse your existing model. Real answer quality must still be assessed on your own test documents.
