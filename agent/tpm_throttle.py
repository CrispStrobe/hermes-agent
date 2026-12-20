"""Token-per-minute (TPM) pacing for provider requests.

Some providers enforce a tokens-per-minute ceiling (OpenAI: per model, per
org). When a large agentic session plus parallel subagents all push requests
at once, the window saturates and every request 429s even though each one is
individually fine.

This module keeps a sliding 60 s window of estimated request tokens per
provider/model and delays a request until the window has room for it. It is
deliberately conservative: the estimate is prompt + tool schemas + the
requested output allowance, so it over-counts rather than under-counts.

Configuration (``config.yaml``)::

    rate_limits:
      enabled: true
      max_wait_seconds: 120        # 0 = wait as long as needed
      tpm:
        default: 0                 # 0 / absent = unlimited
        openai-api: 900000
        "openai-api:gpt-6.1-terra": 1000000   # provider:model wins

Nothing happens unless a limit is configured for the provider/model, so the
feature is opt-in and safe to ship enabled.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Optional

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60.0
_KEY_SEP = "|"
_CFG_TTL_SECONDS = 2.0

_LOCK = threading.Lock()
_WINDOWS: dict[str, deque[tuple[float, int]]] = {}
_CFG: dict[str, Any] = {}
_CFG_AT = 0.0


def _now() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _cfg() -> dict[str, Any]:
    """The ``rate_limits`` config block, re-read at most every 2 s."""
    global _CFG, _CFG_AT
    now = _now()
    if now - _CFG_AT < _CFG_TTL_SECONDS:
        return _CFG
    block: dict[str, Any] = {}
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        candidate = cfg.get("rate_limits")
        if isinstance(candidate, dict):
            block = candidate
    except Exception:  # config unavailable must never break a request
        logger.debug("TPM throttle: config unavailable", exc_info=True)
    _CFG, _CFG_AT = block, now
    return block


def resolve_tpm(cfg: dict[str, Any], provider: str, model: str) -> int:
    """Configured tokens-per-minute for this route (0 = unlimited).

    Precedence: ``provider:model`` → ``provider`` → ``default``.
    """
    table = cfg.get("tpm") if isinstance(cfg, dict) else None
    if not isinstance(table, dict):
        return 0
    for key in (f"{provider}:{model}", provider, "default"):
        if not key:
            continue
        value = table.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 0


def estimate_request_tokens(api_kwargs: Any) -> int:
    """Rough token count for one request: prompt + tools + requested output."""
    if not isinstance(api_kwargs, dict):
        return 0
    messages = api_kwargs.get("messages")
    if not isinstance(messages, list):
        # Responses API payloads carry ``input`` instead of ``messages``.
        messages = api_kwargs.get("input") if isinstance(api_kwargs.get("input"), list) else []
    tools = api_kwargs.get("tools") if isinstance(api_kwargs.get("tools"), list) else None
    instructions = api_kwargs.get("instructions")
    system_prompt = instructions if isinstance(instructions, str) else ""

    prompt_tokens = 0
    try:
        from agent.model_metadata import estimate_request_tokens_rough

        prompt_tokens = estimate_request_tokens_rough(
            messages, system_prompt=system_prompt, tools=tools
        )
    except Exception:
        logger.debug("TPM throttle: token estimator unavailable", exc_info=True)
        # Conservative fallback: ~4 chars per token plus per-message overhead.
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            prompt_tokens += len(str(content or "")) // 4 + 4
        prompt_tokens += len(system_prompt) // 4

    output_tokens = 0
    for field in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        value = api_kwargs.get(field)
        if isinstance(value, (int, float)) and value > 0:
            output_tokens = int(value)
            break

    return max(int(prompt_tokens), 0) + max(output_tokens, 0)


def plan_wait(
    window: deque[tuple[float, int]], tokens: int, tpm: int, now: float
) -> tuple[float, int]:
    """Seconds to wait before ``tokens`` fit, and tokens currently used.

    Expired entries are dropped from ``window`` as a side effect.
    """
    cutoff = now - WINDOW_SECONDS
    while window and window[0][0] <= cutoff:
        window.popleft()
    used = sum(entry_tokens for _, entry_tokens in window)
    if used + tokens <= tpm:
        return 0.0, used

    needed = used + tokens - tpm
    freed = 0
    wait = 0.0
    for stamp, entry_tokens in window:
        freed += entry_tokens
        wait = max(wait, stamp + WINDOW_SECONDS - now)
        if freed >= needed:
            break
    if freed < needed:
        # The whole window cannot free enough (single request > tpm): wait one
        # full window rather than spinning.
        wait = max(wait, WINDOW_SECONDS)
    return max(wait, 0.0), used


def throttle(
    agent: Any,
    api_kwargs: Any,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> None:
    """Block until the request fits the configured TPM window (no-op if unset).

    Never raises: pacing must not break a turn. When the required wait would
    exceed ``max_wait_seconds`` the request is sent anyway so the provider's
    own 429 can trigger the normal retry/fallback path.
    """
    try:
        cfg = _cfg()
        if not cfg.get("enabled", True):
            return
        provider = provider or str(getattr(agent, "provider", "") or "")
        model = model or str(getattr(agent, "model", "") or "")
        tpm = resolve_tpm(cfg, provider, model)
        if tpm <= 0:
            return
        tokens = estimate_request_tokens(api_kwargs)
        if tokens <= 0:
            return

        base_url = str(getattr(agent, "base_url", "") or "")
        key = _KEY_SEP.join((provider, base_url, model))
        max_wait = float(cfg.get("max_wait_seconds", 120) or 0)
        deadline = _now() + max_wait if max_wait > 0 else None
        announced = False

        while True:
            now = _now()
            with _LOCK:
                window = _WINDOWS.setdefault(key, deque())
                wait, used = plan_wait(window, tokens, tpm, now)
                if wait <= 0:
                    window.append((now, tokens))
                    return

            if deadline is not None and now + wait > deadline:
                logger.warning(
                    "TPM throttle: %s needs %.1fs (used %d + %d > %d/min, max_wait %.0fs) — sending anyway",
                    key, wait, used, tokens, tpm, max_wait,
                )
                with _LOCK:
                    _WINDOWS[key].append((_now(), tokens))
                return

            if not announced:
                announced = True
                message = (
                    f"⏳ TPM throttle: waiting {wait:.0f}s for {provider}/{model} "
                    f"({used + tokens:,} of {tpm:,} tokens/min)"
                )
                emit = getattr(agent, "_emit_diagnostic_status", None)
                if callable(emit):
                    try:
                        emit(message)
                    except Exception:  # pragmatic: status UI is best-effort
                        logger.debug("TPM throttle: status emit failed", exc_info=True)
                logger.info(
                    "TPM throttle: waiting %.1fs for %s (used %d + %d > %d/min)",
                    wait, key, used, tokens, tpm,
                )
            _sleep(min(wait, 5.0))
    except Exception:
        logger.debug("TPM throttle skipped", exc_info=True)


def reset_state() -> None:
    """Clear windows and the config cache (tests / explicit refresh)."""
    global _CFG, _CFG_AT
    with _LOCK:
        _WINDOWS.clear()
    _CFG, _CFG_AT = {}, 0.0
