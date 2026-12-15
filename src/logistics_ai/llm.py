"""One measured, logged, rate-limited LLM call.

`call_model` sends one prompt to Gemini and returns a `CallResult` with the
text, the token counts, the latency and the list-price cost. Every successful
call appends one JSON line to `logs/calls.jsonl`, so later experiments and
evals can be analysed from the log instead of from print statements.

The module has two kinds of code:

- Provider-neutral: `CallResult`, `cost_usd`, `log_call`, the throttle and
  the retry loop. These stay when a second provider arrives.
- Gemini-specific: the section marked "Gemini" near the end. It builds the
  request config, reads the response, and decides which SDK errors are
  worth retrying. A second provider gets its own version of that section.
"""

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# --- Models -----------------------------------------------------------------
# Exact model codes from https://ai.google.dev/gemini-api/docs/models
# (checked 2026-12-15). Pinned on purpose: a "latest" alias can move to a new
# model overnight, which silently changes output quality, price and token
# counts, and makes old log lines impossible to compare with new ones.
FLASH = "gemini-3.8-flash"
FLASH_LITE = "gemini-3.5-flash-lite"

# --- Prices -----------------------------------------------------------------
# Paid tier ("Standard") list prices in USD per 1M tokens, from
# https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-15).
# We are on the free tier, but we log what the call WOULD cost when paid,
# because that is the number that matters for a production estimate.
# The page labels output as "Output price (including thinking tokens)".
# Neither model has a price tier by prompt size.
# NOTE: gemini-3.8-flash is at an introductory price until 2026-12-31;
# from 2027-01-01 it is $1.50 input and $7.50 output. Update this dict then.
PRICES_USD_PER_1M_TOKENS = {
    FLASH: {"input": 0.75, "output": 3.75},
    FLASH_LITE: {"input": 0.30, "output": 2.50},
}

# --- Rate limiting and retry --------------------------------------------------
# Free-tier requests per minute. Read from the GEMINI_RPM env var; the
# default is deliberately below the free-tier limits of both models.
DEFAULT_RPM = 5
MAX_ATTEMPTS = 5  # first try + 4 retries
BASE_DELAY_S = 2.0  # backoff: 2s, 4s, 8s, 16s ...
MAX_DELAY_S = 60.0  # ... but never more than this between attempts

# src/logistics_ai/llm.py -> parents[2] is the repo root.
LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "calls.jsonl"


@dataclass(frozen=True)
class CallResult:
    """What one model call returned and what it cost."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    latency_ms: float
    cost_usd: float
    finish_reason: str


def cost_usd(
    model: str, input_tokens: int, output_tokens: int, thinking_tokens: int
) -> float:
    """List-price cost of one call in USD.

    Thinking tokens are billed at the output price: the model generates them
    exactly like answer tokens, it just doesn't show them to you. So they are
    added to the output tokens before multiplying.

    Raises KeyError for a model with no price, so a new model can never be
    logged as costing $0 by accident.
    """
    if model not in PRICES_USD_PER_1M_TOKENS:
        raise KeyError(f"No price for model {model!r}; add it to PRICES_USD_PER_1M_TOKENS")
    price = PRICES_USD_PER_1M_TOKENS[model]
    billed_output_tokens = output_tokens + thinking_tokens
    return (
        input_tokens * price["input"] + billed_output_tokens * price["output"]
    ) / 1_000_000


def log_call(result: CallResult, settings: dict, log_path: Path | None = None) -> None:
    """Append one JSON line describing a call to logs/calls.jsonl.

    JSON Lines (one object per line) because appending is cheap and safe, and
    any later script can read the file line by line without loading it all.
    The response text is not logged: the log is for measurements.
    """
    path = log_path or LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": result.model,
        "settings": settings,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "thinking_tokens": result.thinking_tokens,
        "latency_ms": result.latency_ms,
        "cost_usd": result.cost_usd,
        "finish_reason": result.finish_reason,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def call_model(
    prompt: str,
    model: str = FLASH_LITE,
    *,
    system_instruction: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    thinking_level: str | None = None,
    client: genai.Client | None = None,
) -> CallResult:
    """Send one prompt to Gemini; return the text, tokens, latency and cost.

    Settings left as None use the model's own default. `thinking_level` is
    "minimal", "low", "medium" or "high" (Gemini 3.5+ models reject the older
    token-count `thinking_budget`). `client` exists so tests can pass a fake.

    Each attempt waits for the rate limiter first; 429s and 5xx errors are
    retried with backoff. Latency covers only the attempt that succeeded, not
    the time spent waiting, so it measures the model, not our throttle.
    """
    if client is None:
        client = _default_client()
    config = _gemini_config(system_instruction, temperature, max_output_tokens, thinking_level)

    def send_once():
        _wait_for_rate_limit()
        start = time.perf_counter()
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        latency_ms = (time.perf_counter() - start) * 1000
        return response, latency_ms

    response, latency_ms = _with_retry(send_once, _gemini_is_retryable)

    input_tokens, output_tokens, thinking_tokens = _gemini_token_counts(response)
    result = CallResult(
        text=response.text or "",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        latency_ms=round(latency_ms, 1),
        cost_usd=cost_usd(model, input_tokens, output_tokens, thinking_tokens),
        finish_reason=_gemini_finish_reason(response),
    )
    settings = {
        "system_instruction": system_instruction is not None,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "thinking_level": thinking_level,
    }
    log_call(result, settings)
    return result


# --- Throttle and retry (provider-neutral) ------------------------------------

_last_request_at: float | None = None  # time.monotonic() of the last request


def _wait_for_rate_limit() -> None:
    """Sleep until at least 60 / GEMINI_RPM seconds have passed since the last request.

    Spacing requests evenly is simpler than a token bucket and never bursts,
    which is what a free-tier per-minute limit wants. Not thread-safe: this
    module makes one call at a time.
    """
    global _last_request_at
    rpm = int(os.environ.get("GEMINI_RPM", DEFAULT_RPM))
    min_gap_s = 60.0 / rpm
    if _last_request_at is not None:
        wait_s = _last_request_at + min_gap_s - time.monotonic()
        if wait_s > 0:
            time.sleep(wait_s)
    _last_request_at = time.monotonic()


def _with_retry(send_once, is_retryable):
    """Call send_once(); on a retryable error, wait and try again.

    The wait is the server's own retry delay when the error carries one,
    otherwise exponential backoff (2s, 4s, 8s ... capped at MAX_DELAY_S).
    Up to 1s of random jitter is added so that several clients that failed
    together don't all retry in the same instant. Any other error, or the
    last attempt's error, is raised unchanged.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return send_once()
        except errors.APIError as err:
            if not is_retryable(err) or attempt == MAX_ATTEMPTS:
                raise
            delay_s = _server_retry_delay_s(err)
            if delay_s is None:
                delay_s = min(MAX_DELAY_S, BASE_DELAY_S * 2 ** (attempt - 1))
            time.sleep(delay_s + random.uniform(0, 1))


def _server_retry_delay_s(err: errors.APIError) -> float | None:
    """The retry delay the server asked for, in seconds, or None.

    Google APIs put it in the error body as a RetryInfo detail:
    {"error": {"details": [{"@type": "...RetryInfo", "retryDelay": "17s"}]}}
    """
    body = err.details if isinstance(err.details, dict) else {}
    body = body.get("error", body)  # the SDK may or may not unwrap "error"
    for detail in body.get("details", []):
        delay = detail.get("retryDelay") if isinstance(detail, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


# --- Gemini -------------------------------------------------------------------

_client: genai.Client | None = None


def _default_client() -> genai.Client:
    """Create the Gemini client once. It reads GEMINI_API_KEY from the environment."""
    global _client
    if _client is None:
        load_dotenv()  # copies .env into os.environ; existing env vars win
        _client = genai.Client()
    return _client


def _gemini_config(
    system_instruction: str | None,
    temperature: float | None,
    max_output_tokens: int | None,
    thinking_level: str | None,
) -> types.GenerateContentConfig:
    """Build the request config. None fields are left out, so the model default applies."""
    thinking = types.ThinkingConfig(thinking_level=thinking_level) if thinking_level else None
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_config=thinking,
    )


def _gemini_is_retryable(err: errors.APIError) -> bool:
    """Retry rate limits (429) and server errors (5xx). Never a 400, 401 or 403:
    those fail the same way every time, so retrying only burns quota and time."""
    if isinstance(err, errors.ServerError):
        return True
    return isinstance(err, errors.ClientError) and err.code == 429


def _gemini_token_counts(response: types.GenerateContentResponse) -> tuple[int, int, int]:
    """(input, output, thinking) tokens. Any count Gemini leaves out is 0.

    candidates_token_count is the visible answer only; thinking tokens are
    reported separately in thoughts_token_count, and are None when the model
    did not think.
    """
    usage = response.usage_metadata
    if usage is None:
        return 0, 0, 0
    return (
        usage.prompt_token_count or 0,
        usage.candidates_token_count or 0,
        usage.thoughts_token_count or 0,
    )


def _gemini_finish_reason(response: types.GenerateContentResponse) -> str:
    """Why generation stopped, e.g. "STOP" or "MAX_TOKENS".

    "NO_CANDIDATES" means Gemini returned no answer at all (for example a
    blocked prompt); "UNKNOWN" means a candidate came back without a reason.
    """
    if not response.candidates:
        return "NO_CANDIDATES"
    reason = response.candidates[0].finish_reason
    return reason.value if reason is not None else "UNKNOWN"
