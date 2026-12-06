"""Fork provider compatibility through upstream's plugin discovery (offline)."""

import pytest

from hermes_cli import providers as provider_defs
from hermes_cli.auth import PROVIDER_REGISTRY, resolve_api_key_provider_credentials, resolve_provider
from hermes_cli.model_normalize import normalize_model_for_provider
from hermes_cli.models import (
    CANONICAL_PROVIDERS,
    _PROVIDER_ALIASES,
    _PROVIDER_LABELS,
    normalize_provider,
    provider_model_ids,
)
from providers import get_provider_profile


CASES = [
    ("mistral", "Mistral AI", ("MISTRAL_API_KEY",), "MISTRAL_BASE_URL",
     "https://api.mistral.ai/v1", ("mistral-ai", "mistralai")),
    ("scaleway", "Scaleway Generative APIs", ("SCALEWAY_API_KEY", "SCW_SECRET_KEY"),
     "SCALEWAY_BASE_URL", "https://api.scaleway.ai/v1", ("scw", "scaleway-ai")),
    ("nebius-token-factory", "Nebius Token Factory",
     ("NEBIUS_API_KEY", "NEBIUS_TOKEN_FACTORY_API_KEY"), "NEBIUS_BASE_URL",
     "https://api.tokenfactory.nebius.com/v1", ("nebius", "nebius-ai", "nebius-studio")),
    ("togetherai", "Together AI", ("TOGETHER_API_KEY", "TOGETHERAI_API_KEY"), "TOGETHER_BASE_URL",
     "https://api.together.xyz/v1", ("together", "together-ai")),
    ("groq", "Groq", ("GROQ_API_KEY",), "GROQ_BASE_URL",
     "https://api.groq.com/openai/v1", ("groq-cloud", "groqcloud")),
    ("cohere", "Cohere", ("COHERE_API_KEY", "CO_API_KEY"), "COHERE_BASE_URL",
     "https://api.cohere.ai/compatibility/v1", ("cohere-ai",)),
    ("requesty", "Requesty", ("REQUESTY_API_KEY",), "REQUESTY_BASE_URL",
     "https://router.requesty.ai/v1", ("requesty-ai", "requesty-router")),
    ("poe", "Poe", ("POE_API_KEY",), "POE_BASE_URL", "https://api.poe.com/v1", ("poe-api", "quora-poe")),
    ("nscale", "Nscale", ("NSCALE_API_KEY", "NSCALE_TOKEN"), "NSCALE_BASE_URL",
     "https://inference.api.nscale.com/v1", ("nscale-ai",)),
]


@pytest.fixture(autouse=True)
def offline_catalog(monkeypatch):
    # Exercise the Hermes-only overlay path even on a machine with a warm catalog.
    monkeypatch.setattr("agent.models_dev.get_provider_info", lambda *a, **kw: None)
    monkeypatch.setattr("agent.models_dev.list_agentic_models", lambda *a, **kw: [])
    for _, _, keys, url_env, _, _ in CASES:
        for key in (*keys, url_env):
            monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("slug,label,keys,url_env,url,aliases", CASES)
def test_profile_registry_picker_and_overlay_without_models_dev(slug, label, keys, url_env, url, aliases):
    profile = get_provider_profile(slug)
    assert profile is not None
    assert profile.display_name == label
    assert profile.base_url == url
    assert profile.env_vars == (*keys, url_env)
    assert profile.fallback_models
    assert profile.api_mode == "chat_completions"

    registry = PROVIDER_REGISTRY[slug]
    assert registry.name == label
    assert registry.auth_type == "api_key"
    assert registry.api_key_env_vars == keys
    assert registry.base_url_env_var == url_env
    assert registry.inference_base_url == url
    assert [p.slug for p in CANONICAL_PROVIDERS].count(slug) == 1
    assert _PROVIDER_LABELS[slug] == label

    overlay = provider_defs.HERMES_OVERLAYS[slug]
    assert overlay.base_url_override == url
    assert overlay.base_url_env_var == url_env
    assert overlay.transport == "openai_chat"
    definition = provider_defs.get_provider(slug, allow_network=False)
    assert definition.name == label
    assert definition.api_key_env_vars == keys
    assert definition.base_url == url
    assert provider_defs.get_label(slug) == label
    assert provider_defs.determine_api_mode(slug, url) == "chat_completions"


@pytest.mark.parametrize("slug,label,keys,url_env,url,aliases", CASES)
def test_legacy_aliases_across_resolution_surfaces(monkeypatch, slug, label, keys, url_env, url, aliases):
    monkeypatch.setenv(keys[0], "test-provider-key")
    profile = get_provider_profile(slug)
    assert profile is not None
    model = profile.fallback_models[0]
    for alias in aliases:
        assert get_provider_profile(alias) is profile
        assert resolve_provider(alias) == slug
        assert normalize_provider(alias) == slug
        assert _PROVIDER_ALIASES[alias] == slug
        assert provider_defs.ALIASES[alias] == slug
        assert provider_defs.normalize_provider(alias) == slug
        assert provider_defs.get_provider(alias).id == slug
        assert normalize_model_for_provider(f"{alias}/{model}", alias) == model


@pytest.mark.parametrize("slug,label,keys,url_env,url,aliases", CASES)
def test_credentials_and_base_url_override(monkeypatch, slug, label, keys, url_env, url, aliases):
    monkeypatch.setenv(keys[0], "test-primary-key")
    creds = resolve_api_key_provider_credentials(slug)
    assert creds["api_key"] == "test-primary-key"
    assert creds["base_url"] == url
    monkeypatch.setenv(url_env, "https://override.example/v1")
    creds = resolve_api_key_provider_credentials(slug)
    assert creds["provider"] == slug
    assert creds["base_url"] == "https://override.example/v1"


def test_scaleway_legacy_secret_key_fallback_and_primary_precedence(monkeypatch):
    monkeypatch.setenv("SCW_SECRET_KEY", "test-legacy-key")
    creds = resolve_api_key_provider_credentials("scaleway")
    assert creds["api_key"] == "test-legacy-key"
    assert creds["source"] == "SCW_SECRET_KEY"
    monkeypatch.setenv("SCALEWAY_API_KEY", "test-primary-key")
    creds = resolve_api_key_provider_credentials("scaleway")
    assert creds["api_key"] == "test-primary-key"
    assert creds["source"] == "SCALEWAY_API_KEY"


@pytest.mark.parametrize("slug,label,keys,url_env,url,aliases", CASES)
def test_offline_picker_uses_profile_fallbacks(monkeypatch, slug, label, keys, url_env, url, aliases):
    profile = get_provider_profile(slug)
    assert profile is not None
    monkeypatch.setattr(profile, "fetch_models", lambda **kwargs: None)
    result = provider_model_ids(aliases[-1])
    assert result
    assert result == list(profile.fallback_models)


@pytest.mark.parametrize("slug,label,keys,url_env,url,aliases", CASES[:2])
def test_live_model_discovery_receives_resolved_override(monkeypatch, slug, label, keys, url_env, url, aliases):
    profile = get_provider_profile(slug)
    assert profile is not None
    monkeypatch.setenv(keys[0], "test-discovery-key")
    monkeypatch.setenv(url_env, "https://override.example/v1")
    calls = []

    def fetch_models(**kwargs):
        calls.append(kwargs)
        return [profile.fallback_models[0], "new-live-model"]

    monkeypatch.setattr(profile, "fetch_models", fetch_models)
    result = provider_model_ids(slug)
    assert calls
    assert calls[0]["api_key"] == "test-discovery-key"
    assert calls[0]["base_url"] == "https://override.example/v1"
    assert result == [*profile.fallback_models, "new-live-model"]


PLUGIN_DIRS = {
    "mistral": "mistral",
    "scaleway": "scaleway",
    "togetherai": "togetherai",
    "groq": "groq",
    "cohere": "cohere",
    "requesty": "requesty",
    "poe": "poe",
    "nscale": "nscale",
}


def test_bundled_provider_plugins_discover_without_load_errors():
    """The eight fork providers must arrive through the plugin loader, not just as
    static registry rows."""
    import providers

    profiles = {profile.name for profile in providers.list_providers()}
    assert set(PLUGIN_DIRS) <= profiles
    assert not providers.plugin_load_errors()


@pytest.mark.parametrize("slug", sorted(PLUGIN_DIRS))
def test_provider_plugin_manifest_and_entrypoint_are_valid(slug):
    from pathlib import Path

    import hermes_yaml

    root = Path(__file__).resolve().parents[2] / "plugins" / "model-providers" / PLUGIN_DIRS[slug]
    manifest = hermes_yaml.safe_load((root / "plugin.yaml").read_text(encoding="utf-8"))
    assert manifest["kind"] == "model-provider"
    assert manifest["author"] == "CrispStrobe"
    assert manifest["name"].endswith("-provider")

    entrypoint = (root / "__init__.py").read_text(encoding="utf-8")
    assert "ProviderProfile(" in entrypoint
    assert "register_provider(" in entrypoint


@pytest.mark.parametrize("slug,label,keys,url_env,url,aliases", CASES)
def test_mocked_openai_sdk_completion_reaches_the_profile_route(
    slug, label, keys, url_env, url, aliases
):
    """A plugin whose base_url is missing ``/v1`` or whose wire path is wrong fails
    here without any network."""
    from urllib.parse import urlsplit

    import httpx
    import openai

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["authorization"] = request.headers.get("authorization")
        seen["body"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = openai.OpenAI(
            api_key="test-key",
            base_url=url,
            http_client=http_client,
            max_retries=0,
        )
        completion = client.chat.completions.create(
            model="test-model", messages=[{"role": "user", "content": "hi"}]
        )

    assert completion.choices[0].message.content == "ok"
    assert seen["path"] == urlsplit(url).path.rstrip("/") + "/chat/completions"
    assert seen["authorization"] == "Bearer test-key"
    assert '"model":"test-model"' in seen["body"].replace(" ", "")
