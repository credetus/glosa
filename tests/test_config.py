"""Backend/Limits configuration: credential scoping, timeouts and budgets."""

from __future__ import annotations

import pytest

from glosa import GlosaClient
from glosa.config import DEFAULT_LIMITS, MIN_CONTEXT_CHARS, Backend, Limits
from glosa.errors import ConfigError, InvalidInputError

PRIMARY = {
    "base_url": "https://api.example.com/v1",
    "api_key": "sk-PRIMARY-SECRET",
    "headers": {"X-Org": "org-1"},
}


def _primary() -> Backend:
    return Backend.from_value(PRIMARY, use_env=False)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com/v1",
        "https://api.example.com/v2/",
        "https://API.EXAMPLE.com:443/v1",
    ],
)
def test_same_server_inherits_credentials(url: str) -> None:
    b = Backend.from_value({"base_url": url}, fallback=_primary())
    assert b.api_key == "sk-PRIMARY-SECRET" and dict(b.headers) == {"X-Org": "org-1"}


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.com/v1",  # downgraded to plain http
        "https://api.example.com:8443/v1",  # another port
        "https://other.example.com/v1",  # another host
        "http://127.0.0.1:8000/v1",  # a local server
    ],
)
def test_other_server_gets_no_credentials(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ENV-SECRET")
    b = Backend.from_value({"base_url": url}, fallback=_primary())
    assert b.api_key is None and b.headers == ()
    # explicit credentials are always used as given
    b = Backend.from_value({"base_url": url, "api_key": "sk-local"}, fallback=_primary())
    assert b.api_key == "sk-local"


def test_non_secret_settings_are_still_inherited_across_servers() -> None:
    primary = Backend.from_value(
        {**PRIMARY, "timeout": 42, "total_timeout": 99, "reasoning_effort": "low"}, use_env=False
    )
    b = Backend.from_value({"base_url": "http://127.0.0.1:8000/v1"}, fallback=primary)
    assert (b.timeout, b.total_timeout, b.reasoning_effort) == (42, 99, "low")


def test_chat_backend_on_another_server_does_not_receive_the_index_key(tmp_path) -> None:
    client = GlosaClient(
        index={"model": "m", "backend": PRIMARY, "storage_path": str(tmp_path)},
        chat={"backend": {"base_url": "http://127.0.0.1:9/v1"}},
    )
    chat_backend = client.chat_config.backend
    assert chat_backend is not None
    resolved = Backend.from_value(chat_backend, fallback=client.index_config.backend)
    assert resolved.api_key is None and resolved.headers == ()
    assert "sk-PRIMARY-SECRET" not in repr(client)


def test_total_timeout_is_validated_and_shown() -> None:
    assert Backend().total_timeout == 1800.0
    b = Backend.from_value({"total_timeout": 5}, use_env=False)
    assert b.total_timeout == 5.0 and "total_timeout=5.0" in repr(b)
    for bad in (0, -1, "x", True, float("nan"), 10**9):
        with pytest.raises(ConfigError):
            Backend.from_value({"total_timeout": bad}, use_env=False)


def test_document_budgets() -> None:
    assert DEFAULT_LIMITS.max_page_chars == 100_000
    assert DEFAULT_LIMITS.max_total_chars == 25_000_000
    assert DEFAULT_LIMITS.max_parse_seconds == 900
    small = Limits.from_value({"max_total_chars": 1000, "max_parse_seconds": 2})
    assert (small.max_total_chars, small.max_parse_seconds) == (1000, 2)
    with pytest.raises(ConfigError):
        Limits.from_value({"max_parse_seconds": 0})


def test_per_call_max_context_chars_has_the_config_floor(tmp_path) -> None:
    client = GlosaClient(index={"model": "m", "storage_path": str(tmp_path)})
    with pytest.raises(InvalidInputError, match=str(MIN_CONTEXT_CHARS)):
        client.chat("hi", max_context_chars=5)
    with pytest.raises(ConfigError):
        GlosaClient(chat={"max_context_chars": 500})


def test_chat_on_another_server_sends_no_index_credentials(mock_llm, tmp_path) -> None:
    from mock_llm import chat_response

    client = GlosaClient(
        index={"model": "m", "backend": PRIMARY, "storage_path": str(tmp_path)},
        chat={"backend": {"base_url": mock_llm.base_url}},
    )
    mock_llm.enqueue(chat_response("hello"))
    assert client.chat("hi") == "hello"
    headers = {k.lower() for k in mock_llm.requests[0]["headers"]}
    assert "authorization" not in headers and "x-org" not in headers
    # a per-call backend override is scoped the same way
    mock_llm.enqueue(chat_response("again"))
    assert client.chat("hi", backend={"timeout": 30}) == "again"
    headers = {k.lower() for k in mock_llm.requests[1]["headers"]}
    assert "authorization" not in headers and "x-org" not in headers
    client.close()
