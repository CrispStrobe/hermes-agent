"""Tests for agent.tpm_throttle (client-side TPM pacing)."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture()
def tpm(monkeypatch):
    mod = importlib.import_module("agent.tpm_throttle")
    mod.reset_state()
    yield mod
    mod.reset_state()


class FakeAgent:
    provider = "openai-api"
    model = "gpt-test"
    base_url = "https://api.openai.test/v1"


def _fake_clock(monkeypatch, mod, start=1000.0):
    clock = [start]
    sleeps: list[float] = []

    monkeypatch.setattr(mod, "_now", lambda: clock[0])

    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(mod, "_sleep", _sleep)
    return clock, sleeps


def test_resolve_tpm_precedence(tpm):
    cfg = {"tpm": {"default": 100, "openai-api": 200, "openai-api:gpt-test": 300}}
    assert tpm.resolve_tpm(cfg, "openai-api", "gpt-test") == 300
    assert tpm.resolve_tpm(cfg, "openai-api", "other") == 200
    assert tpm.resolve_tpm(cfg, "mistral", "x") == 100
    assert tpm.resolve_tpm({}, "openai-api", "gpt-test") == 0


def test_resolve_tpm_ignores_disabled_values(tpm):
    cfg = {"tpm": {"openai-api": 0, "default": -5}}
    assert tpm.resolve_tpm(cfg, "openai-api", "m") == 0


def test_plan_wait_empty_window(tpm):
    from collections import deque

    window: deque = deque()
    wait, used = tpm.plan_wait(window, 500, 1000, 1000.0)
    assert wait == 0.0
    assert used == 0


def test_plan_wait_waits_for_expiry(tpm):
    from collections import deque

    window = deque([(1000.0, 900)])
    # 900 used + 300 new > 1000 -> the 900-token entry must age out.
    wait, used = tpm.plan_wait(window, 300, 1000, 1000.0)
    assert used == 900
    assert wait == pytest.approx(60.0)

    # Half a window later, the same entry frees at t+60 -> 30s to go.
    window = deque([(1000.0, 900)])
    wait, _ = tpm.plan_wait(window, 300, 1000, 1030.0)
    assert wait == pytest.approx(30.0)


def test_plan_wait_drops_expired_entries(tpm):
    from collections import deque

    window = deque([(900.0, 5000), (1000.0, 100)])
    wait, used = tpm.plan_wait(window, 200, 1000, 1000.0)
    assert used == 100  # the 900s entry expired
    assert wait == 0.0


def test_plan_wait_single_request_over_limit(tpm):
    from collections import deque

    wait, _ = tpm.plan_wait(deque(), 5000, 1000, 1000.0)
    assert wait == pytest.approx(60.0)


def test_estimate_request_tokens_includes_output(tpm):
    kwargs = {
        "messages": [{"role": "user", "content": "x" * 4000}],
        "max_tokens": 500,
    }
    estimate = tpm.estimate_request_tokens(kwargs)
    assert estimate >= 500 + 900  # prompt (~1000) + output allowance


def test_throttle_records_then_waits(tpm, monkeypatch):
    monkeypatch.setattr(tpm, "_cfg", lambda: {"enabled": True, "max_wait_seconds": 120, "tpm": {"openai-api": 1000}})
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 600)
    _clock, sleeps = _fake_clock(monkeypatch, tpm)

    tpm.throttle(FakeAgent(), {})          # 600/1000 -> immediate
    tpm.throttle(FakeAgent(), {})          # 1200/1000 -> waits out the window

    assert sleeps, "second request should have waited"
    assert sum(sleeps) == pytest.approx(60.0, abs=0.5)


def test_throttle_sends_when_wait_exceeds_max(tpm, monkeypatch):
    monkeypatch.setattr(tpm, "_cfg", lambda: {"enabled": True, "max_wait_seconds": 5, "tpm": {"openai-api": 1000}})
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 900)
    _clock, sleeps = _fake_clock(monkeypatch, tpm)

    tpm.throttle(FakeAgent(), {})          # 900/1000
    tpm.throttle(FakeAgent(), {})          # would need 60 s > max_wait 5 s -> send anyway

    assert sleeps == []


def test_throttle_disabled_is_noop(tpm, monkeypatch):
    monkeypatch.setattr(tpm, "_cfg", lambda: {"enabled": False, "tpm": {"openai-api": 1}})
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 10**9)
    _clock, sleeps = _fake_clock(monkeypatch, tpm)

    tpm.throttle(FakeAgent(), {})
    tpm.throttle(FakeAgent(), {})
    assert sleeps == []


def test_rate_limits_registered_in_defaults():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    block = DEFAULT_CONFIG.get("rate_limits")
    assert isinstance(block, dict)
    assert block["enabled"] is True
    assert "tpm" in block


def test_estimate_request_tokens_responses_payload(tpm):
    """The Codex/Responses path carries ``input``/``instructions``, not ``messages``."""
    kwargs = {
        "input": [{"role": "user", "content": "x" * 4000}],
        "instructions": "y" * 400,
        "max_output_tokens": 300,
    }
    estimate = tpm.estimate_request_tokens(kwargs)
    assert estimate >= 300 + 900


def test_estimate_request_tokens_ignores_malformed_payload(tpm):
    assert tpm.estimate_request_tokens(None) == 0
    assert tpm.estimate_request_tokens({"messages": "not-a-list"}) == 0
    assert tpm.estimate_request_tokens({"input": "not-a-list"}) == 0


def test_throttle_records_under_concurrency(tpm, monkeypatch):
    """The sliding window is shared by parallel subagents; no concurrent append may be lost."""
    import threading

    monkeypatch.setattr(
        tpm,
        "_cfg",
        lambda: {"enabled": True, "max_wait_seconds": 0, "tpm": {"openai-api": 10**9}},
    )
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 10)
    monkeypatch.setattr(tpm, "_sleep", lambda seconds: None)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(10):
                tpm.throttle(FakeAgent(), {})
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    key = "|".join((FakeAgent.provider, FakeAgent.base_url, FakeAgent.model))
    assert len(tpm._WINDOWS[key]) == 80


def test_throttle_survives_status_emit_failure(tpm, monkeypatch):
    class EmitBoom(FakeAgent):
        def _emit_diagnostic_status(self, message):
            raise RuntimeError("ui gone")

    monkeypatch.setattr(
        tpm,
        "_cfg",
        lambda: {"enabled": True, "max_wait_seconds": 120, "tpm": {"openai-api": 1000}},
    )
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 600)
    _clock, sleeps = _fake_clock(monkeypatch, tpm)

    tpm.throttle(EmitBoom(), {})
    tpm.throttle(EmitBoom(), {})

    assert sleeps, "pacing must continue when the status surface is gone"


def test_throttle_sleep_failure_is_contained(tpm, monkeypatch):
    monkeypatch.setattr(
        tpm,
        "_cfg",
        lambda: {"enabled": True, "max_wait_seconds": 120, "tpm": {"openai-api": 1000}},
    )
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 600)

    def boom(_seconds: float) -> None:
        raise RuntimeError("interrupted")

    monkeypatch.setattr(tpm, "_sleep", boom)

    tpm.throttle(FakeAgent(), {})  # 600/1000 -> recorded
    tpm.throttle(FakeAgent(), {})  # waits -> sleep raises -> contained, not recorded

    key = "|".join((FakeAgent.provider, FakeAgent.base_url, FakeAgent.model))
    assert len(tpm._WINDOWS[key]) == 1


def test_throttle_windows_are_per_route(tpm, monkeypatch):
    monkeypatch.setattr(
        tpm, "_cfg", lambda: {"enabled": True, "tpm": {"default": 100}}
    )
    monkeypatch.setattr(tpm, "estimate_request_tokens", lambda kwargs: 10)
    monkeypatch.setattr(tpm, "_sleep", lambda seconds: None)

    class OtherRoute(FakeAgent):
        base_url = "https://other.test/v1"

    tpm.throttle(FakeAgent(), {})
    tpm.throttle(OtherRoute(), {})

    assert len(tpm._WINDOWS) == 2


def test_nonstreaming_dispatch_paces_before_sending(tpm, monkeypatch):
    """Every send path goes through ``throttle``; the shared non-streaming dispatcher
    is the one seam all four api_modes pass through."""
    from agent.chat_completion_helpers import _dispatch_nonstreaming_api_request

    calls = []
    monkeypatch.setattr(
        tpm, "throttle", lambda agent, api_kwargs, **kwargs: calls.append(api_kwargs)
    )

    class FakeAgentWithCodex(FakeAgent):
        api_mode = "codex_responses"

        def _run_codex_stream(self, api_kwargs, client=None, on_first_delta=None):
            return "response"

    result = _dispatch_nonstreaming_api_request(
        FakeAgentWithCodex(), {"model": "m"}, make_client=lambda *a, **k: None
    )

    assert result == "response"
    assert calls == [{"model": "m"}]
