# logistics-ai

Learning and portfolio repo: AI systems for logistics, growing phase by phase from document extraction to RAG, evals, agents, and production hardening. The owner is a senior full-stack (JS/TS) engineer learning Python and AI engineering. The plan lives in `../../ROADMAP.md`.

## Coding rule: Claude Code writes, the owner reads

Claude Code writes all code in this repo. The owner makes the design decisions and learns by reading every line. This replaced an earlier hybrid rule on 2026-12-11.

- **Interview targets.** The owner will be asked to walk through these, so keep them small, plain Python, and free of library magic. Prefer one readable function over a clever abstraction. Add a short docstring that says what the piece does and why it is built this way.
  - LLM call wrapper, token and cost accounting, call logger.
  - Chunking; retrieval fusion (RRF); reranker gating and the abstain threshold.
  - Eval metrics (recall@k, MRR, nDCG), judge rubrics and prompts, judge–human agreement stats.
  - Agent loop, loop and budget guards, idempotency handling.
  - Model routing logic.
- **Plumbing.** Scaffolding, FastAPI boilerplate, UI (Next.js), DB schema and migrations, Docker, CI, mock services, PDF rendering, fixture and synthetic-data scripts. Write these with normal care; the owner skims them.
- **Explain back.** After writing code, summarize the key decisions and the alternatives you rejected. Walk through each interview-target piece step by step. Flag any Python idiom a JS developer could miss, such as mutable default arguments, falsy empty containers, or `is` vs `==`. The owner must be able to explain a piece before committing it.

## Stack

- Python 3.12 managed by `uv`: `uv add` for dependencies, `uv run` to execute. Never `pip install`.
- LLM provider: Gemini through the `google-genai` SDK on the free tier. The second provider (OpenRouter, OpenAI-compatible API) arrives in week 4. Do not add the Anthropic SDK to this repo.
- Model IDs are pinned as exact strings in constants, never floating "latest" aliases.
- Config comes from `.env` (python-dotenv, or `uv run --env-file .env`). `.env.example` documents every key.

## Rules

- **Data:** synthetic or public only. Never real employer data, customer names, or documents.
- **Secrets:** never read, print, log, or commit `.env` or any API key.
- **Free-tier rate limits:** every LLM call path throttles and retries a 429 with backoff.
- **Call logging:** every call logs model, settings, prompt/output/thinking tokens, latency, list-price cost, and finish reason to `logs/calls.jsonl` (gitignored).
- **Tests:** pytest. For LLM output, assert properties (schema validity, required fields, citations), never exact strings.
- **Git:** the owner commits and pushes. Stage changes and propose a commit message; don't commit.

## Layout

The layout grows by phase:

- `experiments/` — weekly learning experiments
- `src/logistics_ai/` — application code (from week 1: `llm.py` wrapper, cost, logger)
  - The package name stays `logistics_ai`; it names the domain. Modules and subpackages are named for what they build: `extraction/`, `rag/`, `evals/`, `agents/`. Create each one when its phase starts, not before.
- `data/synthetic/` — generated documents (from week 2)
- `logs/` — call logs, gitignored
