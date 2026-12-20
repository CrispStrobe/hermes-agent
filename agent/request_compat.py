from dataclasses import dataclass
import logging
from typing import Any, Literal
from urllib.parse import urlparse

logger = logging.getLogger(__name__)
_MISSING = object()


def request_compat_inputs(agent: Any, *, profile: Any = _MISSING) -> dict[str, Any]:
    provider = getattr(agent, "provider", "") or ""
    if profile is _MISSING:
        try:
            from providers import get_provider_profile
            profile = get_provider_profile(provider)
        except Exception:  # health: allow BLE001 -- match the builder's profile lookup fallback
            profile = None
    return {"model": getattr(agent, "model", "") or "", "provider": provider,
            "base_url": getattr(agent, "base_url", "") or "", "profile": profile}


@dataclass(frozen=True)
class RequestCompat:
    max_tokens_param: str | None
    system_role: Literal["system", "developer"]
    prompt_cache_key: bool
    unsupported_params: frozenset[str]


def _model_declarations(provider: str, model: str, profile: Any, config=None):
    from agent.models_dev import _explicit_model_override
    capabilities = getattr(profile, "model_capabilities", {}) if profile is not None else {}
    return (capabilities.get(model, {}) if isinstance(capabilities, dict) else {},
            _explicit_model_override(provider, model, config=config))


def _validated_declarations(layers, fields):
    result = {}
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        for key in fields:
            if key not in layer:
                continue
            value = layer[key]
            if key == "max_tokens_param":
                valid = isinstance(value, str) and value in ("max_tokens", "max_completion_tokens")
            elif key == "system_role":
                valid = value in ("system", "developer")
            elif key in ("prompt_cache_key", "stream_usage"):
                valid = isinstance(value, bool)
            else:
                valid = isinstance(value, (list, tuple, set, frozenset)) and all(
                    isinstance(item, str) and bool(item) for item in value)
                if valid:
                    for required in frozenset(value) & {"model", "messages"}:
                        logger.debug("Ignoring required request parameter in unsupported_params: %s", required)
                    value = frozenset(value) - {"model", "messages"}
            if valid:
                result[key] = value
            else:
                logger.debug("Ignoring invalid request compatibility override %s: %r", key, value)
    return result


def stream_usage_policy(agent: Any) -> tuple[bool, bool]:
    from agent.gemini_urls import is_native_gemini_base_url

    inputs = request_compat_inputs(agent)
    fields = _validated_declarations(_model_declarations(inputs["provider"], inputs["model"], inputs["profile"]),
                                      ("stream_usage", "unsupported_params"))
    remove = fields.get("stream_usage") is False or "stream_options" in fields.get("unsupported_params", ())
    add = not remove and not is_native_gemini_base_url(inputs["base_url"]) and not getattr(agent, "_stream_options_unsupported", False)
    return add, remove


def apply_stream_policy(kwargs: dict, agent: Any) -> None:
    add, remove = stream_usage_policy(agent)
    if add:
        kwargs["stream_options"] = {"include_usage": True}
    elif remove:
        kwargs.pop("stream_options", None)


def resolve_request_compat(*, model: str, provider: str = "", base_url: str = "", profile: Any = None,
                           supports_prompt_cache_key: bool = False, config: dict | None = None,
                           role_model: str | None = None) -> RequestCompat:
    """Resolve exact profile model declarations and alias/case-aware user overrides.

    Unsupported params filter optional top-level builder keys; middleware may reintroduce them.
    Stream usage is resolved separately at stream open from the current declarations.
    Matching max_tokens_param, system_role, prompt_cache_key, stream_usage or
    unsupported_params keys take effect even if previously ignored; without these
    declarations, request behavior stays unchanged.
    """
    from agent.prompt_builder import DEVELOPER_ROLE_MODELS

    role_name = role_model if role_model is not None else (model or "").lower()
    role = "developer" if any(p in role_name for p in DEVELOPER_ROLE_MODELS) else "system"
    try:
        cache_host = (urlparse(str(base_url or "").strip()).hostname or "").lower() == "api.openai.com"
    except (TypeError, ValueError):
        cache_host = False
    cache = bool(getattr(profile, "supports_prompt_cache_key", False)) if profile is not None else (
        bool(supports_prompt_cache_key) or cache_host)
    fields = _validated_declarations(_model_declarations(provider, model, profile, config=config),
                                      ("max_tokens_param", "system_role", "prompt_cache_key", "unsupported_params"))
    return RequestCompat(fields.get("max_tokens_param"), fields.get("system_role", role),
                         fields.get("prompt_cache_key", cache), fields.get("unsupported_params", frozenset()))


def alias_tool_search_bridge_for_xai(agent, transport, tools_for_api):
    """xAI chat-completions reserves ``tool_search`` and 400s when the bridge declares
    it (#95003): rename the wire declaration; ``normalize_response`` maps calls back
    via the transport's ``_last_wire_aliases`` (reset here so a stale map can't
    reverse-map a name this request never aliased). Deep-copy first (#27907)."""
    if transport is not None and hasattr(transport, "_last_wire_aliases"):
        transport._last_wire_aliases = {}
    is_xai_chat = agent.provider in {"xai", "xai-oauth"} or agent._base_url_hostname == "api.x.ai"
    if not (is_xai_chat and tools_for_api):
        return tools_for_api
    try:
        import copy as _copy_xai
        from agent.transports.chat_completions import _rename_tool_search_bridge_for_xai
        has_bridge = any(
            (t.get("function") or {}).get("name") == "tool_search" for t in tools_for_api if isinstance(t, dict)
        )
        if has_bridge:
            tools_for_api = _copy_xai.deepcopy(tools_for_api)
            tools_for_api, alias_map = _rename_tool_search_bridge_for_xai(tools_for_api)
            if transport is not None:
                transport._last_wire_aliases = alias_map
    except Exception as exc:
        logger.warning("%s⚠️ Failed to alias tool_search bridge for xAI: %s", getattr(agent, "log_prefix", ""), exc)
    return tools_for_api


def filter_tools_for_route(agent, tools: list | None) -> list | None:
    """Drop tools a specific route cannot accept (``agent.provider_tool_exclusions``).

    Some gateways validate the tool *schema* and reject the whole request over a
    parameter they dislike — LLM7 400s on any tool exposing image params, which would
    otherwise force a global ``disabled_toolsets: [vision]`` and cost every model
    ``vision_analyze``. Keys match the provider id or any substring of ``base_url``
    (case-insensitive); values are tool names omitted from the wire payload only — the
    agent keeps them for every other route, so a mid-session fallback restores them.
    """
    if not tools:
        return tools
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
        rules = (cfg.get("agent") or {}).get("provider_tool_exclusions") or {}
    except Exception:
        logger.debug("Unable to load route tool exclusions", exc_info=True)
        return tools
    if not isinstance(rules, dict) or not rules:
        return tools
    provider = (getattr(agent, "provider", "") or "").strip().lower()
    base_url = (getattr(agent, "base_url", "") or "").strip().lower()
    excluded: set[str] = set()
    for key, names in rules.items():
        match = str(key).strip().lower()
        if not match or not (match == provider or (base_url and match in base_url)):
            continue
        if isinstance(names, str):
            excluded.add(names)
        elif isinstance(names, (list, tuple, set)):
            excluded.update(str(n) for n in names)
    if not excluded:
        return tools
    kept = [t for t in tools if ((t.get("function") or {}).get("name")) not in excluded]
    return kept or tools
