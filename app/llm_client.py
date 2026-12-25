"""
Provider-agnostic LLM client.

call_llm(system_prompt, user_prompt) returns the answer text as an LLMAnswer:
a plain str that also carries `.answered_by` ("provider · model"), whichever
backend is configured in config.LLM_PROVIDER. With LLM_PROVIDER="auto",
providers are tried in config.AUTO_PROVIDER_ORDER (Groq with key rotation,
then SambaNova, DeepSeek, OpenRouter and a local Ollama).

Which model answered travels on the returned string rather than only in a
module global: the API serves requests from a thread pool and Streamlit runs
each session in its own thread, so a global written by one request could be
read by another. LAST_ANSWERED_BY is still set for the single-threaded CLI
scripts.

Speed optimizations:
- `stop` sequences let the generation halt as soon as the model finishes
  the useful part of its answer (e.g. right after the closing ";" of a
  SQL query), instead of letting it keep rambling.
- `max_tokens` caps generation length as a safety net.
- Ollama calls set `keep_alive` so the model stays resident in memory
  between requests instead of being reloaded from disk every time.
- Responses are cached in-process (lru_cache): since every provider is
  called with temperature=0, the same (system_prompt, user_prompt) pair
  is deterministic, so repeated questions are instant on a cache hit.

Robustness:
- LLMConnectionError is raised (instead of an unhandled requests
  exception bubbling up as a raw traceback) whenever the configured
  backend can't be reached, answers with a malformed body, or stops at
  max_tokens before finishing. Callers catch this one exception type
  regardless of provider, and "auto" moves on to the next provider.

Observability: every real provider call writes one LLM_CALL line to the
audit log with provider, model, a hash of the prompt pair, attempt, latency,
token usage and outcome, so a bad answer can be traced to the exact prompt
version and model that produced it. Cache hits make no call and log no
LLM_CALL line; LLM_ANSWERED is logged for every call_llm(), hit or not.
"""

from functools import lru_cache
import hashlib
import logging
import re
import time

import requests
from app import config

logger = logging.getLogger(__name__)
# Warnings also go to stderr: a host such as Render shows stderr in its logs,
# and the audit file is lost when the instance restarts.
_stderr_handler = logging.StreamHandler()
_stderr_handler.setLevel(logging.WARNING)
logger.addHandler(_stderr_handler)

# "provider · model" of the last call_llm() answer (cache hits included), for
# the single-threaded CLI scripts. Code that can run concurrently (the engine,
# so the UI and the API) reads LLMAnswer.answered_by instead.
LAST_ANSWERED_BY: str | None = None


class LLMAnswer(str):
    """The answer text, plus which "provider · model" produced it.

    A str subclass so every caller that treats the answer as text keeps
    working unchanged, while the engine can read who answered from the value
    itself instead of from a module global shared between threads.
    """

    answered_by: str | None = None

    def __new__(cls, text: str, answered_by: str | None):
        obj = super().__new__(cls, text)
        obj.answered_by = answered_by
        return obj


class LLMConnectionError(Exception):
    """Raised when the configured LLM backend can't be reached or times out."""


class LLMRateLimitError(LLMConnectionError):
    """Raised on an HTTP 429 from any provider.

    A subclass rather than a message check, so call_llm_until() can recognise
    a rate limit the same way whatever wording each provider's error uses,
    while existing callers that catch LLMConnectionError keep working.
    `retry_after` is how many seconds the provider asks to wait, 5 when it
    does not say.
    """

    def __init__(self, message: str, retry_after: float = 5.0):
        super().__init__(message)
        self.retry_after = retry_after


# Longest total wait, per call_llm_until(), worth making a person sit through.
# A per-minute limit usually clears within it; a spent daily quota does not, so
# that one is raised at once.
MAX_RATE_LIMIT_WAIT_SECONDS = 30


# First-line openers of the leaked planning preamble ("I need to: 1. ... 2. ...").
# The numbered-list stripping below only runs when the text starts with one of
# these, so a genuine numbered list in an answer (e.g. the weekly report's
# recommendations) is never mistaken for leaked reasoning.
_PLANNING_PREAMBLE = re.compile(
    r"^\s*(i need to|i will|i'll|i should|let me|let's|my plan|steps?\b|first,? i)",
    re.IGNORECASE,
)


def _strip_reasoning_leak(text: str) -> str:
    """Some free/routed models leak their chain-of-thought into the content
    field instead of a separate 'reasoning' field. Strip common patterns:
    explicit <think>/<reasoning> tags, and a numbered "I need to: ..." style
    preamble some instruction-following-weak models produce before the real
    answer. Best-effort only -- the prompt-level instruction and the
    reasoning:exclude API param are the primary fixes, this is a fallback.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.IGNORECASE | re.DOTALL)

    lines = text.strip().split("\n")
    if not _PLANNING_PREAMBLE.match(lines[0]):
        return text.strip()

    last_numbered_idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*\d+[\.\)]\s", line):
            last_numbered_idx = i
    if last_numbered_idx is not None and last_numbered_idx < len(lines) - 1:
        remainder = "\n".join(lines[last_numbered_idx + 1 :]).strip()
        if remainder:
            text = remainder

    return text.strip()


# "Policy: I cannot provide this...". A real answer can open with a caveat
# ("Safety: I cannot tell why, but Gouvy averaged 6 minutes"), so the verb must
# be about answering at all, and a text with a figure in it is never a refusal.
_LONG_REFUSAL = re.compile(
    r"(?is)[\s*]*(safety|moderation|policy)[\s*]*[:\-][\s*]*"
    r"((i['\u2019]m\s+)?sorry\s*[,.]?\s*(but\s+)?|d\u00e9sol\u00e9e?\s*[,.]?\s*(mais\s+)?)?"
    r"(i\s+(can\s*not|can['\u2019]?t|will\s+not|won['\u2019]?t)|i(['\u2019]m|\s+am)\s+(unable|not\s+able)\s+to"
    r"|je\s+ne\s+peux\s+pas)\s+"
    r"(provide|help|assist|answer|comply|share|discuss|respond|r\u00e9pondre|aider|vous\s+aider|fournir)\b\D*"
)


def is_meta_line(text: str) -> bool:
    """True for text that is never an answer: empty, or a moderation line.

    Stricter than looks_like_leaked_meta(), which only asks for a retry:
    "Aucun retard." and "Safety-related incidents aside, Gouvy..." look like a
    leak but can be the right answer. So apart from "User safety:", an opener
    counts only when at most 30 characters follow it, or when the model then
    refuses in the first person (_LONG_REFUSAL).
    """
    return not text.strip() or bool(
        re.match(r"(?i)\s*user\s+safety\s*:", text)
        or re.fullmatch(r"(?is)(user\s+safety|safety|moderation|policy)\b.{0,30}", text.strip())
        or _LONG_REFUSAL.fullmatch(text)
    )


def looks_like_leaked_meta(text: str) -> bool:
    """Heuristic check for the 'User Safety: safe' style leak: a short,
    meta-sounding fragment instead of an actual multi-word answer. Used as
    the is_valid check for consultant/free-text calls with call_llm_until.
    """
    stripped = text.strip()
    return len(stripped) < 20 or bool(
        re.match(r"(?i)(user\s+safety|safety\s*[:\-]|moderation|policy\s*[:\-])", stripped)
    )


def call_llm(
    system_prompt: str,
    user_prompt: str,
    stop: tuple[str, ...] | None = None,
    max_tokens: int | None = None,
    _attempt: int = 0,
) -> LLMAnswer:
    """Route the call to whichever provider is configured.

    `stop` must be a tuple (not a list) so the call is hashable for caching.
    `_attempt` is not sent to the API -- it only changes the cache key, so
    call_llm_until() below can retry a flaky response instead of replaying
    the same cached bad result.
    """
    global LAST_ANSWERED_BY
    text, answered_by = _call_llm_cached(
        config.LLM_PROVIDER, system_prompt, user_prompt, stop, max_tokens, _attempt
    )
    LAST_ANSWERED_BY = answered_by
    logger.info(f"LLM_ANSWERED | by={answered_by} | attempt={_attempt}")
    return LLMAnswer(_strip_reasoning_leak(text), answered_by)


def call_llm_until(
    system_prompt: str,
    user_prompt: str,
    is_valid,
    stop: tuple[str, ...] | None = None,
    max_tokens: int | None = None,
    max_attempts: int = 3,
) -> LLMAnswer:
    """Call the LLM, retrying (bypassing the cache each time) while
    is_valid(result) is False. Free-tier auto-routers (e.g. OpenRouter's
    openrouter/free) occasionally land on a flaky backing model even at
    temperature=0 -- e.g. leaking a stray moderation/meta line instead of
    the actual SQL. Retrying with a fresh call recovers from this most of
    the time. Returns the last output that is not a meta line even if
    never valid (or the meta line when there is nothing else), so the
    caller can still surface a clean error instead of hanging forever.

    A 429 rate-limit error waits as long as the provider asks, then retries,
    unless the waits add up to more than MAX_RATE_LIMIT_WAIT_SECONDS; any other
    LLMConnectionError (bad key, backend down, etc.) is not retried, since
    that won't fix it. When the retries stop on an error, an earlier answer
    that failed is_valid is returned rather than lost: the caller already
    handles one, e.g. by naming its unchecked figures.
    """
    result = LLMAnswer("", None)
    waited = 0.0
    for attempt in range(max_attempts):
        try:
            answer = call_llm(system_prompt, user_prompt, stop=stop, max_tokens=max_tokens, _attempt=attempt)
        except LLMConnectionError as e:
            wait = e.retry_after if isinstance(e, LLMRateLimitError) else float("inf")
            waited += wait
            if attempt == max_attempts - 1 or waited > MAX_RATE_LIMIT_WAIT_SECONDS:
                if not is_meta_line(result):
                    return result
                raise
            time.sleep(wait)
            continue
        if is_valid(answer):
            return answer
        # An empty or meta-line retry must not replace an earlier real answer.
        if not result or not is_meta_line(answer):
            result = answer
    return result


def model_of(provider: str) -> str:
    """Model name for a provider, or the fallback order for "auto"."""
    return {
        "auto": " → ".join(config.AUTO_PROVIDER_ORDER),
        "deepseek": config.DEEPSEEK_MODEL,
        "groq": config.GROQ_MODEL,
        "ollama": config.OLLAMA_MODEL,
        "openrouter": config.OPENROUTER_MODEL,
        "sambanova": config.SAMBANOVA_MODEL,
        "anthropic": config.ANTHROPIC_MODEL,
    }.get(provider, "unknown")


def _prompt_hash(system_prompt: str, user_prompt: str) -> str:
    """Short, stable fingerprint of a prompt pair for the audit log.

    The log keeps no prompt text (the user prompt holds the question and the
    rows), but a hash still tells whether two answers came from the same
    prompt version.
    """
    digest = hashlib.sha256(f"{system_prompt}\x00{user_prompt}".encode("utf-8"))
    return digest.hexdigest()[:12]


def _call_one_provider(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    stop: tuple[str, ...] | None,
    max_tokens: int | None,
    attempt: int = 0,
) -> str:
    """Call one provider, log one LLM_CALL line, and return the answer text.

    A response body that does not have the expected shape (a KeyError, an
    IndexError, invalid JSON...) or a request error the provider function did
    not handle (a body cut off mid-transfer) is turned into an
    LLMConnectionError, so "auto" falls back to the next provider instead of
    crashing on it.
    """
    providers = {
        "deepseek": _call_deepseek,
        "ollama": _call_ollama,
        "groq": _call_groq,
        "openrouter": _call_openrouter,
        "sambanova": _call_sambanova,
        "anthropic": _call_anthropic,
    }
    if provider not in providers:
        raise LLMConnectionError(f"Unknown LLM_PROVIDER: {provider}")

    started = time.monotonic()
    usage: dict = {}
    outcome = "ok"
    try:
        try:
            text, usage = providers[provider](system_prompt, user_prompt, stop, max_tokens)
        except (requests.exceptions.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
            # Only the type, and no chained traceback: for a key that is not a
            # valid HTTP header, the exception text holds the key itself, and
            # this message reaches the public chat, the API and the audit log.
            raise LLMConnectionError(
                f"{provider} call failed or returned a malformed response ({type(e).__name__})."
            ) from None
    except LLMConnectionError as e:
        outcome = f"{type(e).__name__}: {str(e)[:400]}"
        raise
    finally:
        logger.info(
            f"LLM_CALL | provider={provider} | model={model_of(provider)}"
            f" | prompt_sha={_prompt_hash(system_prompt, user_prompt)} | attempt={attempt}"
            f" | latency_ms={round((time.monotonic() - started) * 1000)}"
            f" | prompt_tokens={usage.get('prompt_tokens')}"
            f" | completion_tokens={usage.get('completion_tokens')} | outcome={outcome}"
        )
    return text


@lru_cache(maxsize=256)
def _call_llm_cached(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    stop: tuple[str, ...] | None,
    max_tokens: int | None,
    _attempt: int,
) -> tuple[str, str]:
    """Return (text, "provider · model") for whoever actually answered.

    With provider "auto", config.AUTO_PROVIDER_ORDER is tried in turn and the
    first provider that answers wins. Any LLMConnectionError moves on to the
    next one. If all fail and at least one of them was rate-limited, the
    error is a rate limit, so call_llm_until() backs off and retries: waiting
    can free that provider, whereas the others (no key, server down) would
    fail the same way again. Otherwise it is a plain connection error listing
    each provider's failure.
    """
    if provider != "auto":
        text = _call_one_provider(provider, system_prompt, user_prompt, stop, max_tokens, _attempt)
        return text, f"{provider} · {model_of(provider)}"

    errors: list[tuple[str, LLMConnectionError]] = []
    for candidate in config.AUTO_PROVIDER_ORDER:
        try:
            text = _call_one_provider(candidate, system_prompt, user_prompt, stop, max_tokens, _attempt)
        except LLMConnectionError as e:
            logger.info(f"LLM_FALLBACK | provider={candidate} | error={e}")
            errors.append((candidate, e))
            continue
        return text, f"{candidate} · {model_of(candidate)}"

    summary = " | ".join(f"{name}: {e}" for name, e in errors)
    waits = [e.retry_after for _, e in errors if isinstance(e, LLMRateLimitError)]
    if waits:
        # The longest wait still worth making, not the shortest: a provider that
        # gives no delay counts as 5 s, which would retry before Groq is free.
        wait = max((w for w in waits if w <= MAX_RATE_LIMIT_WAIT_SECONDS), default=min(waits))
        raise LLMRateLimitError(f"No provider answered and at least one is rate-limited. {summary}", wait)
    raise LLMConnectionError(f"No LLM provider answered. {summary}")


def _rate_limit_error(name: str, response) -> LLMRateLimitError:
    """The error for a 429, with its Retry-After; the provider's reason is logged."""
    _log_error_detail(name, response)
    try:
        wait = max(0.0, float(response.headers["retry-after"]))
    except (KeyError, ValueError):  # absent, or given as a date
        return LLMRateLimitError(f"{name} rate limit hit. Wait a moment and try again.")
    delay = f"{wait:.0f} s" if wait < 120 else f"{wait / 60:.0f} min"
    return LLMRateLimitError(f"{name} rate limit hit. Try again in about {delay}.", wait)


def _log_error_detail(name: str, response) -> None:
    """Log the provider's own error message (audit log and stderr), if it gave one.

    A 429 says which limit was hit (per minute or per day, tokens or
    requests) only in its body, so the operator needs it. It stays out of the
    exception because that text reaches the public chat and the API, and the
    message can name the account or the organization.
    """
    try:
        body = response.json()
    except ValueError:
        return
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    if message:
        logger.warning(f"LLM_ERROR_DETAIL | provider={name} | said={str(message)[:300]!r}")


def _openai_usage(data: dict) -> dict:
    """Token counts from an OpenAI-compatible response, {} when absent."""
    usage = data.get("usage") or {}
    return {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")}


def _call_ollama(
    system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    options = {"temperature": 0}
    if max_tokens:
        options["num_predict"] = max_tokens
    if stop:
        options["stop"] = list(stop)

    try:
        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": options,
                "keep_alive": "30m",  # keep the model resident between requests
            },
            timeout=300,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise LLMConnectionError(
            f"Can't reach Ollama at {config.OLLAMA_BASE_URL}. Make sure it's running "
            f"(`ollama serve`) and that the model is pulled (`ollama pull {config.OLLAMA_MODEL}`)."
        ) from e
    except requests.exceptions.Timeout as e:
        raise LLMConnectionError(
            "Ollama timed out after 300s. The model may still be loading, or this "
            "machine may be too slow for it -- try a smaller model."
        ) from e
    except requests.exceptions.RequestException as e:
        raise LLMConnectionError(f"Ollama request failed: {e}") from e

    data = response.json()
    # Ollama reports a generation stopped by num_predict as done_reason "length".
    if data.get("done_reason") == "length":
        raise LLMConnectionError(f"Ollama answer was cut off at max_tokens={max_tokens} before it finished.")
    usage = {"prompt_tokens": data.get("prompt_eval_count"), "completion_tokens": data.get("eval_count")}
    return data["message"]["content"].strip(), usage


class _LLMInvalidKeyError(LLMConnectionError):
    """A provider rejected one specific API key: Groq then tries the next one."""


def _call_openai_compatible(
    name: str,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    stop: tuple[str, ...] | None,
    max_tokens: int | None,
    **extra,
) -> tuple[str, dict]:
    """POST one chat completion to an OpenAI-compatible API and map its errors.

    Shared by DeepSeek, SambaNova, Groq and OpenRouter. `name` is the display
    name; upper-cased it is also the prefix of the provider's variables in
    .env. `extra` holds the payload fields only one provider needs.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        **extra,
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if stop:
        payload["stop"] = list(stop)

    env = name.upper()
    try:
        response = requests.post(
            url, headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=60
        )
        response.raise_for_status()
    except (requests.exceptions.InvalidHeader, UnicodeError):
        # The key holds a character no HTTP header can carry. The exception
        # text contains the key, so it is neither quoted nor chained.
        raise _LLMInvalidKeyError(f"{name} API key has an invalid character (check {env}_API_KEY in .env).") from None
    except requests.exceptions.ConnectionError as e:
        raise LLMConnectionError(f"Can't reach {name}'s API. Check your internet connection.") from e
    except requests.exceptions.Timeout as e:
        raise LLMConnectionError(f"{name} API timed out after 60s.") from e
    except requests.exceptions.HTTPError as e:
        status = response.status_code
        # _rate_limit_error() logs a 429 itself, and a 401 body can quote part of the key.
        if status not in (401, 429):
            _log_error_detail(name, response)
        if status == 403:  # also a blocked network or model
            raise _LLMInvalidKeyError(
                f"{name} refused the request (HTTP 403)."
                f" Check {env}_API_KEY in .env and the account's access to '{model}'."
            ) from e
        if status == 401:
            raise _LLMInvalidKeyError(f"{name} API key is missing or invalid (check {env}_API_KEY in .env).") from e
        if status == 402:
            raise LLMConnectionError(f"{name} account balance is insufficient.") from e
        if status == 404:
            raise LLMConnectionError(f"{name} model '{model}' not found (check {env}_MODEL in .env): {e}") from e
        if status == 429:
            raise _rate_limit_error(name, response) from e
        raise LLMConnectionError(f"{name} API error (model '{model}'): {e}") from e

    data = response.json()
    if "error" in data and data["error"]:  # OpenRouter reports some failures in a 200 body
        _log_error_detail(name, response)
        raise LLMConnectionError(f"{name} API error (model '{model}').")
    return _complete_content(data, name, max_tokens), _openai_usage(data)


def _call_deepseek(
    system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    """Call DeepSeek's hosted API.

    `stop` is passed through: DeepSeek returns its reasoning in a separate
    reasoning_content field, and a ";" stop was checked not to cut the answer.
    """
    return _call_openai_compatible(
        "DeepSeek", f"{config.DEEPSEEK_BASE_URL.rstrip('/')}/chat/completions",
        config.DEEPSEEK_API_KEY, config.DEEPSEEK_MODEL, system_prompt, user_prompt, stop, max_tokens,
    )


def _call_sambanova(
    system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    """Call SambaNova Cloud.

    Second in "auto", after Groq: a free cloud tier with its own quota, so a
    Groq rate limit does not have to fall through to the paid DeepSeek
    credit. With no key configured it fails before any HTTP call, so "auto"
    skips it at no cost.
    """
    if not config.SAMBANOVA_API_KEY:
        raise LLMConnectionError("No SambaNova API key configured (set SAMBANOVA_API_KEY in .env).")
    return _call_openai_compatible(
        "SambaNova", config.SAMBANOVA_URL,
        config.SAMBANOVA_API_KEY, config.SAMBANOVA_MODEL, system_prompt, user_prompt, stop, max_tokens,
    )


# Index into config.GROQ_API_KEYS of the key that last answered, so the next
# call starts there instead of re-hitting keys already known to be exhausted.
_groq_key_index = 0


def _call_groq(
    system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    """Call Groq, rotating through config.GROQ_API_KEYS.

    Groq's free tier caps gpt-oss-120b at 8K tokens a minute and 200,000
    tokens a day, and its 429 names the organization the limit applies to: at
    least the daily cap is shared by every key of one Groq account. Extra keys
    therefore add capacity only when they come from different accounts. One
    Text-to-SQL call is about 3.9K prompt tokens (see docs/deep-dive.md), so
    one organization serves about 40 questions a day (each also makes a
    consultant call). On a 429 or a rejected
    key the next key is tried; any other error is raised at once, since
    another key would not fix a bad model name or an outage.
    """
    global _groq_key_index
    keys = config.GROQ_API_KEYS
    if not keys:
        raise LLMConnectionError("No Groq API key configured (set GROQ_API_KEY in .env).")

    last_error: LLMConnectionError | None = None
    limits: list[LLMRateLimitError] = []
    for offset in range(len(keys)):
        index = (_groq_key_index + offset) % len(keys)
        try:
            result = _call_groq_with_key(keys[index], system_prompt, user_prompt, stop, max_tokens)
        except (LLMRateLimitError, _LLMInvalidKeyError) as e:
            last_error = e
            if isinstance(e, LLMRateLimitError):
                limits.append(e)
            continue
        _groq_key_index = index
        return result

    if limits:  # even if another key was rejected: waiting can free this one
        soonest = min(limits, key=lambda e: e.retry_after)
        raise LLMRateLimitError(
            f"No Groq key could answer and at least one of {len(keys)} is rate-limited. {soonest}",
            soonest.retry_after,
        )
    raise LLMConnectionError(f"No working key among the {len(keys)} in GROQ_API_KEY*: {last_error}")


def _call_groq_with_key(
    api_key: str, system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    """Call Groq's free-tier hosted inference API (OpenAI-compatible) with one key.

    gpt-oss models reason before answering, and that reasoning counts against
    max_tokens and against `stop`: with stop=";" the SQL written inside the
    reasoning ended the generation and the answer came back empty. For them,
    `stop` is not sent (extract_sql() already cuts at the first ";") and
    reasoning_effort is set to "low" to keep the reasoning short.
    """
    extra = {}
    if config.GROQ_MODEL.startswith("openai/gpt-oss"):
        extra["reasoning_effort"] = "low"
        stop = None
    return _call_openai_compatible(
        "Groq", "https://api.groq.com/openai/v1/chat/completions",
        api_key, config.GROQ_MODEL, system_prompt, user_prompt, stop, max_tokens, **extra,
    )


def _complete_content(data: dict, provider_name: str, max_tokens: int | None) -> str:
    """Return the answer text of an OpenAI-compatible response, refusing a cut-off one.

    Reasoning models spend part of max_tokens thinking, so an answer can stop
    mid-sentence (finish_reason "length") while still looking valid to a
    shallow check -- a weekly brief was cut after "Investig" yet started with
    "#". A truncated answer is raised as an error instead, so "auto" moves on
    to the next provider rather than publishing half a report.
    """
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise LLMConnectionError(
            f"{provider_name} answer was cut off at max_tokens={max_tokens} before it finished."
        )
    return (choice["message"].get("content") or "").strip()


def _call_openrouter(
    system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    """Call OpenRouter's OpenAI-compatible API. Free-tier fallback for Groq.

    Sign in at https://openrouter.ai/keys (Google/GitHub/email) and pick any
    model with a ":free" suffix, e.g. "meta-llama/llama-3.1-8b-instruct:free".
    Only the `content` field is used: the `reasoning` field holds the model's
    chain of thought, which is not an answer even when content is empty.
    """
    content, usage = _call_openai_compatible(
        "OpenRouter", "https://openrouter.ai/api/v1/chat/completions",
        config.OPENROUTER_API_KEY, config.OPENROUTER_MODEL, system_prompt, user_prompt, stop, max_tokens,
        # The openrouter/free auto-router can land on a reasoning model that
        # burns its whole token budget "thinking out loud" in the content
        # field before ever answering -- for a deterministic SQL/short-answer
        # task we never want that. This tells OpenRouter to suppress
        # reasoning tokens from the response for any model that supports it.
        reasoning={"exclude": True},
    )
    if not content:
        raise LLMConnectionError(
            "OpenRouter returned an empty response (the free model may be overloaded). "
            "Try again, or set OPENROUTER_MODEL to a specific model in openrouter.ai/models "
            "instead of the openrouter/free auto-router."
        )
    return content, usage


def _call_anthropic(
    system_prompt: str, user_prompt: str, stop: tuple[str, ...] | None, max_tokens: int | None
) -> tuple[str, dict]:
    """Call Claude via the Anthropic API (used for prototyping only)."""
    payload = {
        "model": config.ANTHROPIC_MODEL,
        "max_tokens": max_tokens or 1000,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    if stop:
        payload["stop_sequences"] = list(stop)

    try:
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": config.ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise LLMConnectionError("Can't reach the Anthropic API. Check your internet connection.") from e
    except requests.exceptions.Timeout as e:
        raise LLMConnectionError("Anthropic API timed out after 60s.") from e
    except requests.exceptions.HTTPError as e:
        if response.status_code not in (401, 429):  # as in _call_openai_compatible()
            _log_error_detail("Anthropic", response)
        if response.status_code == 401:
            raise LLMConnectionError("Anthropic API key is missing or invalid (check ANTHROPIC_API_KEY in .env).") from e
        if response.status_code == 429:
            raise _rate_limit_error("Anthropic", response) from e
        raise LLMConnectionError(f"Anthropic API error: {e}") from e

    data = response.json()
    if data.get("stop_reason") == "max_tokens":
        raise LLMConnectionError(f"Anthropic answer was cut off at max_tokens={payload['max_tokens']} before it finished.")
    usage = data.get("usage") or {}
    return data["content"][0]["text"].strip(), {
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
    }
