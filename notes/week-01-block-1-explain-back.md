# Week 1, Block 1: explain-back answers

Answers to the four Block 1 questions about [`llm.py`](../src/logistics_ai/llm.py). Each answer points to the code it describes. Read it with the code open.

## 1. Why are thinking tokens billed as output, and where does the code add them?

**Why.** When a model "thinks", it generates tokens one at a time, exactly as it does for the visible answer. The only difference is that you don't see them. Generating a token costs the provider the same compute whether it is shown or hidden, so Google charges thinking at the output price. The pricing page says so directly: its output row is labelled "Output price (including thinking tokens)". The comment above `PRICES_USD_PER_1M_TOKENS` ([llm.py:46](../src/logistics_ai/llm.py:46)) quotes it.

**Where.** In `cost_usd`, one line adds them ([llm.py:92](../src/logistics_ai/llm.py:92)):

```python
billed_output_tokens = output_tokens + thinking_tokens
```

That sum is multiplied by the output price; input tokens are multiplied by the input price.

**Where the count comes from.** Gemini reports the visible answer in `candidates_token_count` and thinking separately in `thoughts_token_count` ([llm.py:288](../src/logistics_ai/llm.py:288)). `thoughts_token_count` is `None` when the model didn't think, so the code writes `usage.thoughts_token_count or 0`. Without `or 0`, the addition would fail with `None + int`.

**Why it matters.** Thinking can be most of the bill. A short answer with heavy thinking can cost several times more than the visible text suggests. If the code counted only `candidates_token_count`, the logged cost would be wrong, and the E2 experiment (does more thinking buy correctness?) would compare the wrong numbers. The test `test_cost_thinking_billed_as_output` checks that 1M thinking tokens cost the same as 1M output tokens.

## 2. What does the wrapper do on a 429, and why not catch every exception?

**What a 429 is.** HTTP 429 `RESOURCE_EXHAUSTED` means we sent too many requests: we went over the free-tier rate limit. It is temporary, so waiting and trying again usually works.

**What the wrapper does** (`_with_retry`, [llm.py:198](../src/logistics_ai/llm.py:198)):

1. It calls the model. On success it returns at once.
2. On an SDK error (`errors.APIError`), it asks `_gemini_is_retryable` whether it is worth retrying ([llm.py:267](../src/logistics_ai/llm.py:267)). Only a 429 (`ClientError` with `code == 429`) or a 5xx (`ServerError`) counts.
3. It works out how long to wait:
   - First choice: the server's own delay. Google often includes a `RetryInfo` detail such as `"retryDelay": "17s"`, and `_server_retry_delay_s` reads it ([llm.py:219](../src/logistics_ai/llm.py:219)). The server knows when the quota resets, so its number beats our guess.
   - Fallback: exponential backoff, 2s, 4s, 8s, 16s, capped at 60s ([llm.py:215](../src/logistics_ai/llm.py:215)). Doubling gives the quota time to recover without hammering the API.
4. It adds up to 1s of random jitter ([llm.py:216](../src/logistics_ai/llm.py:216)). Without jitter, several clients that failed at the same moment would all retry at the same moment and fail again.
5. It tries again, up to 5 attempts in total. After the 5th failure it re-raises the error, and nothing is logged.

Each retry also passes through the throttle (`_wait_for_rate_limit`), because a retry is a real request and counts against the per-minute limit too.

The throttle exists so that 429s should be rare. It spaces calls `60 / GEMINI_RPM` seconds apart (7.5s with `GEMINI_RPM=8`). The retry is the backstop for when the limit is hit anyway.

**Why not catch every exception.** A retry only helps when the error is temporary.

- A 400 (bad request), 401 (bad key) or 403 (no permission) fails the same way every time. Retrying wastes up to a minute of waiting and burns quota, and then fails anyway. Worse, it hides the real error behind the delay.
- A bug in our own code, such as a `TypeError`, must crash immediately with its traceback so it gets fixed. Catching it would retry a bug five times.

That's why the code catches only `errors.APIError` (SDK HTTP errors) and then retries only 429 and 5xx. The test `test_400_is_not_retried` proves a 400 is raised after one attempt with no sleep.

## 3. Why are the model IDs pinned instead of using a "latest" alias?

The constants are exact strings ([llm.py:34](../src/logistics_ai/llm.py:34)):

```python
FLASH = "gemini-3.8-flash"
FLASH_LITE = "gemini-3.5-flash-lite"
```

An alias like `gemini-flash-latest` is a pointer that Google can move to a newer model at any time, without any change to our code. If that happens:

- **Results stop being comparable.** Week 1 tables, week 4 extraction accuracy and later eval scores would mix two different models without saying so. A score that drops could be our bug or the new model, and we couldn't tell which.
- **Costs go wrong.** `PRICES_USD_PER_1M_TOKENS` is keyed by model ID. An alias has no fixed price, so the logged cost could be silently wrong.
- **Behaviour changes.** Output style, token counts, thinking behaviour and accepted settings can all change. For example, Gemini 3.5+ models reject the older `thinking_budget` setting.

With a pinned ID, every log line names the exact model that produced it. Upgrading becomes a deliberate change: edit the constant, add the price, re-run the evals, and compare.

## 4. What fields does one log line hold, and what will each be used for later?

One line in `logs/calls.jsonl`, written by `log_call` ([llm.py:107](../src/logistics_ai/llm.py:107)):

| Field | Holds | Used later for |
|---|---|---|
| `ts` | UTC time of the call, ISO format | Ordering and filtering runs; checking the real request rate against `GEMINI_RPM`. |
| `model` | Exact pinned model ID | Grouping results by model: Flash vs Flash-Lite now, Gemini vs OpenRouter in week 4, model routing later. |
| `settings` | Temperature, max output tokens, thinking level, whether a system instruction was set | Grouping experiment runs: E2 by thinking level, E3/E7 by temperature, E6 by max output tokens. |
| `input_tokens` | Prompt tokens | E5 characters per token: the experiment knows each text's character count, and the log gives the token count. Also the input part of the cost. |
| `output_tokens` | Visible answer tokens | Answer length; the output part of the cost. |
| `thinking_tokens` | Hidden thinking tokens (0 if none) | E2 (what did more thinking cost?) and E6 (did thinking eat the output budget?). |
| `latency_ms` | Time of the successful request only, not our waits | Latency tables (median, slowest calls); later, choosing a faster model when speed matters. |
| `cost_usd` | Paid list-price cost of the call | E2 cost per 1,000 requests; cost per extracted document in week 3+; budget guards for agents later. |
| `finish_reason` | Why generation stopped, e.g. `STOP`, `MAX_TOKENS` | E6 (did the output get cut off?); spotting truncated or blocked responses before trusting an extraction. |

**What is deliberately not logged:** the prompt and response text. The log is for measurements, so it stays small, and it never holds document content.

**Why JSON Lines:** each call appends one line, so writing is cheap. `summarize_week01.py` in Block 2 can read the file line by line and build the E2–E5 tables without re-running any calls.
