"""Secrets-gated live canaries for the eight bundled fork provider plugins.

Default runs skip these (``addopts`` excludes ``live``). They open the network
only when selected with ``-m live`` *and* the provider's credential is present::

    .venv/bin/python -m pytest tests/hermes_cli/test_crispstrobe_provider_live.py -m live

``scripts/run_tests.sh`` deliberately scrubs credential variables, so live runs
use the test interpreter directly (or a CI lane that injects secrets).

Only ``GET {base_url}/models`` is sent: it proves the plugin's base URL, auth
header and TLS route against the real service without spending tokens. Wire-path
completions stay in the offline sibling test (``httpx.MockTransport``).
"""

import os

import httpx
import pytest

from hermes_cli.auth import resolve_api_key_provider_credentials
from providers import get_provider_profile


LIVE_SLUGS = (
    "mistral",
    "scaleway",
    "togetherai",
    "groq",
    "cohere",
    "requesty",
    "poe",
    "nscale",
)


def _credentials(slug: str) -> dict:
    try:
        credentials = resolve_api_key_provider_credentials(slug)
    except Exception as exc:  # no key configured for this profile
        pytest.skip(f"{slug}: no usable credentials ({exc})")
    if not isinstance(credentials, dict) or not credentials.get("api_key"):
        pytest.skip(f"{slug}: no API key configured")
    return credentials


@pytest.mark.live
@pytest.mark.parametrize("slug", LIVE_SLUGS)
def test_live_models_endpoint_accepts_the_plugin_route(slug):
    profile = get_provider_profile(slug)
    assert profile is not None
    credentials = _credentials(slug)
    base_url = credentials.get("base_url") or profile.base_url
    assert base_url

    response = httpx.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {credentials['api_key']}"},
        timeout=30.0,
    )

    assert response.status_code == 200, (
        f"{slug} {base_url}: HTTP {response.status_code}: {response.text[:300]}"
    )
    body = response.json()
    models = body.get("data") if isinstance(body, dict) else None
    assert isinstance(models, list) and models, f"{slug} {base_url}: empty model list"


@pytest.mark.live
@pytest.mark.parametrize("slug", LIVE_SLUGS)
def test_live_completion_opt_in(slug):
    """One-token completion canary; costs a fraction of a cent. Opt in explicitly."""
    if os.environ.get("HERMES_LIVE_PROVIDER_COMPLETION") != "1":
        pytest.skip("set HERMES_LIVE_PROVIDER_COMPLETION=1 to send a real completion")

    profile = get_provider_profile(slug)
    assert profile is not None
    credentials = _credentials(slug)
    base_url = credentials.get("base_url") or profile.base_url

    # Pick a small model when the route exposes one; otherwise the first listed.
    response = httpx.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {credentials['api_key']}"},
        timeout=30.0,
    )
    response.raise_for_status()
    ids = [
        entry.get("id")
        for entry in (response.json().get("data") or [])
        if isinstance(entry, dict) and entry.get("id")
    ]
    small = next(
        (
            model_id
            for model_id in ids
            if any(tag in model_id.lower() for tag in ("mini", "small", "flash", "lite", "8b", "7b"))
        ),
        ids[0] if ids else None,
    )
    if not small:
        pytest.skip(f"{slug}: no model id to call")

    completion = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {credentials['api_key']}"},
        json={
            "model": small,
            "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
            "max_tokens": 4,
        },
        timeout=60.0,
    )
    assert completion.status_code == 200, (
        f"{slug} {small}: HTTP {completion.status_code}: {completion.text[:300]}"
    )
    body = completion.json()
    assert body.get("choices"), f"{slug} {small}: no choices in {body}"