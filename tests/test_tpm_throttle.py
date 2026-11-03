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
