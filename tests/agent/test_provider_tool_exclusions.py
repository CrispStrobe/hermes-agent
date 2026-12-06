"""Tests for per-route provider tool exclusions (``agent.provider_tool_exclusions``).

Regression coverage for the fork patch that drops tools a specific route cannot
accept (e.g. LLM7 rejects any tool exposing image params) from that route's wire
payload only. The agent keeps the tools for every other route, so a mid-session
fallback restores them.
"""

from types import SimpleNamespace

import pytest

import hermes_cli.config as config_module
from agent.chat_completion_helpers import _filter_tools_for_route


TOOLS = [
    {"type": "function", "function": {"name": "vision_analyze"}},
    {"type": "function", "function": {"name": "bash"}},
]


def _agent(provider: str = "llm7", base_url: str = "https://api.llm7.io/v1"):
    return SimpleNamespace(provider=provider, base_url=base_url)


@pytest.fixture()
def rules(monkeypatch):
    def _install(mapping):
        monkeypatch.setattr(
            config_module,
            "load_config_readonly",
            lambda: {"agent": {"provider_tool_exclusions": mapping}},
        )

    return _install


def _names(tools):
    return [tool["function"]["name"] for tool in tools]


def test_exact_provider_match_drops_only_the_named_tool(rules):
    rules({"LLM7": ["vision_analyze"]})

    filtered = _filter_tools_for_route(_agent(provider="llm7"), TOOLS)

    assert _names(filtered) == ["bash"]


def test_base_url_substring_match_is_case_insensitive(rules):
    rules({"API.LLM7.IO": "vision_analyze"})

    filtered = _filter_tools_for_route(
        _agent(provider="routed", base_url="https://API.LLM7.IO/v1"), TOOLS
    )

    assert _names(filtered) == ["bash"]


def test_unmatched_route_keeps_every_tool(rules):
    rules({"llm7": ["vision_analyze"]})

    filtered = _filter_tools_for_route(
        _agent(provider="openai", base_url="https://api.openai.com/v1"), TOOLS
    )

    assert filtered is TOOLS


def test_switching_route_restores_the_excluded_tools(rules):
    rules({"llm7": ["vision_analyze"]})
    restricted = _agent(provider="llm7")
    unrestricted = _agent(provider="openai", base_url="https://api.openai.com/v1")

    assert _names(_filter_tools_for_route(restricted, TOOLS)) == ["bash"]
    # The exclusion is per request: the agent's tool list was never mutated.
    assert _names(_filter_tools_for_route(unrestricted, TOOLS)) == [
        "vision_analyze",
        "bash",
    ]
    assert _names(TOOLS) == ["vision_analyze", "bash"]


def test_names_may_be_a_string_or_a_sequence(rules):
    rules({"llm7": "vision_analyze", "proxy.example": ("bash",)})

    assert _names(_filter_tools_for_route(_agent(), TOOLS)) == ["bash"]
    assert _names(
        _filter_tools_for_route(
            _agent(provider="other", base_url="https://proxy.example/v1"), TOOLS
        )
    ) == ["vision_analyze"]


def test_excluding_every_tool_falls_back_to_the_original_list(rules):
    # An empty tools array is rejected by some providers; keep the full list.
    rules({"llm7": ["vision_analyze", "bash"]})

    assert _filter_tools_for_route(_agent(), TOOLS) is TOOLS


def test_config_failure_keeps_the_tools(monkeypatch):
    def boom():
        raise RuntimeError("config unavailable")

    monkeypatch.setattr(config_module, "load_config_readonly", boom)

    assert _filter_tools_for_route(_agent(), TOOLS) is TOOLS


def test_malformed_rules_and_tools_are_ignored(rules):
    rules({"llm7": {"not": "a tool list"}})
    assert _filter_tools_for_route(_agent(), TOOLS) is TOOLS

    rules({"llm7": ["vision_analyze"]})
    assert _filter_tools_for_route(_agent(), [{"type": "function"}]) == [
        {"type": "function"}
    ]
    assert _filter_tools_for_route(_agent(), None) is None