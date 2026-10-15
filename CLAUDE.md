# logistics-ai

Learning and portfolio repo: AI systems for logistics, growing phase by phase from document extraction to RAG, evals, agents, and production hardening. The owner is a senior full-stack (JS/TS) engineer learning Python and AI engineering. The plan lives in `../../ROADMAP.md`.

## Coding rule: hybrid

The test is: could an interviewer ask the owner to walk through how X was implemented? If yes, X is a **hand-write zone**.

- **Hand-write zones.** Do not write this code. Give hints, point to docs, review the owner's code, explain trade-offs, and write tests for it when asked. If the owner explicitly asks you to write a specific hand-write piece, do it and say in your summary that it was delegated.
  - LLM call wrapper, token and cost accounting, call logger.
  - Chunking; retrieval fusion (RRF); reranker gating and the abstain threshold.
  - Eval metrics (recall@k, MRR, nDCG), judge rubrics and prompts, judge–human agreement stats.
  - Agent loop, loop and budget guards, idempotency handling.
  - Model routing logic.
  - Everything under `experiments/`.
- **Delegate zones.** Write these freely: project scaffolding, FastAPI boilerplate, UI (Next.js), DB schema and migrations, Docker, CI, mock services, PDF rendering, fixture and synthetic-data scripts.
- **Explain back.** After writing code, summarize the key decisions and the alternatives you rejected. Flag any Python idiom a JS developer could miss, such as mutable default arguments, falsy empty containers, or `is` vs `==`.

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

- `experiments/` — weekly learning experiments (hand-write zone)
- `src/logistics_ai/` — application code (from week 3)
- `data/synthetic/` — generated documents (from week 2)
- `logs/` — call logs, gitignored
