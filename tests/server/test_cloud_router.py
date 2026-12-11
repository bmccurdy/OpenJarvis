"""Regression tests for cloud provider detection and model ID normalization."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from openjarvis.core.types import Message
from openjarvis.server import cloud_router


@pytest.mark.parametrize(
    "model",
    ["gpt-oss", "gpt-oss:20b", "gpt-oss:120b", "gpt-oss-20b", "gpt-oss-120b"],
)
def test_gpt_oss_is_local(model):
    assert cloud_router.get_provider(model) is None
    assert not cloud_router.is_cloud_model(model)


@pytest.mark.parametrize(
    "model,provider",
    [
        ("gpt-4o", "openai"),
        ("claude-sonnet-4-20250514", "anthropic"),
        ("gemini-2.5-pro", "google"),
        ("openai/gpt-oss-20b", "openrouter"),
        ("openrouter/openai/gpt-oss-120b", "openrouter"),
        ("atlascloud/openai/gpt-oss-120b", "atlascloud"),
    ],
)
def test_cloud_models_keep_their_provider(model, provider):
    assert cloud_router.get_provider(model) == provider
    assert cloud_router.is_cloud_model(model)


def test_get_provider_detects_bare_openrouter_id():
    assert cloud_router.get_provider("anthropic/claude-haiku-4.5") == "openrouter"


def test_get_provider_detects_litellm_prefixed_openrouter_id():
    model = "openrouter/anthropic/claude-haiku-4.5"
    assert cloud_router.get_provider(model) == "openrouter"


@pytest.mark.parametrize(
    "requested_model,expected_forwarded_model",
    [
        ("anthropic/claude-haiku-4.5", "anthropic/claude-haiku-4.5"),
        ("openrouter/anthropic/claude-haiku-4.5", "anthropic/claude-haiku-4.5"),
        ("openrouter/auto", "openrouter/auto"),
    ],
)
@pytest.mark.asyncio
async def test_stream_cloud_normalizes_openrouter_model_before_forwarding(
    monkeypatch, requested_model, expected_forwarded_model
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    captured: dict[str, str] = {}

    async def fake_stream_openai(model, messages, temperature, max_tokens, **kwargs):
        captured["model"] = model
        yield "ok"

    monkeypatch.setattr(cloud_router, "_stream_openai", fake_stream_openai)

    tokens = [
        token
        async for token in cloud_router.stream_cloud(
            requested_model, [Message(role="user", content="hi")]
        )
    ]

    assert tokens == ["ok"]
    assert captured["model"] == expected_forwarded_model


def test_load_keys_strips_enclosing_quotes(tmp_path, monkeypatch):
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text(
        'OPENAI_API_KEY="sk-proj-double-quoted"\n'
        "ANTHROPIC_API_KEY='sk-ant-single-quoted'\n"
        "GEMINI_API_KEY=unquoted-key\n"
        'OPENROUTER_API_KEY="sk-or-test"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
    for k in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)

    keys = cloud_router._load_keys()
    assert keys["OPENAI_API_KEY"] == "sk-proj-double-quoted"
    assert keys["ANTHROPIC_API_KEY"] == "sk-ant-single-quoted"
    assert keys["GEMINI_API_KEY"] == "unquoted-key"
    assert keys["OPENROUTER_API_KEY"] == "sk-or-test"


def test_load_keys_utf8_with_unicode_comments(tmp_path, monkeypatch):
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text(
        "# Clé API pour OpenAI 🔑\n"
        'OPENAI_API_KEY="sk-proj-unicode-ok"\n'
        "# 日本語コメント\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    keys = cloud_router._load_keys()
    assert keys["OPENAI_API_KEY"] == "sk-proj-unicode-ok"


def test_load_keys_edge_cases_and_empty_quotes(tmp_path, monkeypatch):
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text(
        'EMPTY_DOUBLE=""\nEMPTY_SINGLE=\'\'\nJUST_ONE=" \nMISMATCHED="test\'\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)

    keys = cloud_router._load_keys()
    assert keys["EMPTY_DOUBLE"] == ""
    assert keys["EMPTY_SINGLE"] == ""
    assert keys["JUST_ONE"] == '"'
    assert keys["MISMATCHED"] == "\"test'"


@pytest.mark.parametrize(
    "model,accepts",
    [
        ("claude-sonnet-4-6", True),
        ("claude-opus-4-6", True),
        ("claude-haiku-4-5", True),
        ("claude-opus-4-7", False),
        ("claude-opus-5-5", False),
        ("claude-sonnet-5-5", False),
        ("claude-haiku-5-5", False),
        ("claude-fable-5-2", False),
    ],
)
def test_anthropic_temperature_only_sent_where_accepted(model, accepts):
    assert cloud_router._anthropic_accepts_temperature(model) is accepts


def test_load_cloud_keys_into_env_fills_only_unset_keys(tmp_path, monkeypatch):
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text(
        'ANTHROPIC_API_KEY="file-anthropic"\n'
        "OPENAI_API_KEY=file-openai\n"
        'GEMINI_API_KEY=""\n'
        "UNRELATED_SETTING=value\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
    for name in cloud_router.CLOUD_KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("UNRELATED_SETTING", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai")

    loaded = cloud_router.load_cloud_keys_into_env()

    assert loaded == ["ANTHROPIC_API_KEY"]
    assert os.environ["ANTHROPIC_API_KEY"] == "file-anthropic"
    assert os.environ["OPENAI_API_KEY"] == "env-openai"  # environment wins
    assert "GEMINI_API_KEY" not in os.environ  # empty value is not a key
    assert "UNRELATED_SETTING" not in os.environ  # only provider keys


def test_cloud_key_status_reports_booleans_only(tmp_path, monkeypatch):
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text(
        'ANTHROPIC_API_KEY="fake-anthropic-key"\nOPENAI_API_KEY=""\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
    for name in cloud_router.CLOUD_KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    status = cloud_router.cloud_key_status()

    assert set(status) == set(cloud_router.CLOUD_KEY_NAMES)
    assert all(isinstance(v, bool) for v in status.values())
    assert status["ANTHROPIC_API_KEY"] is True
    assert status["GEMINI_API_KEY"] is True
    assert status["OPENAI_API_KEY"] is False
    assert status["OPENROUTER_API_KEY"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("loader", ["router", "reload"])
async def test_cloud_key_file_is_utf8_with_windows_default_encoding(
    tmp_path, monkeypatch, loader
):
    """Both file-loading paths preserve quoted keys under a cp1252 locale."""
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_bytes(
        (
            "# assistant ❤\n"
            'OPENAI_API_KEY="fake-openai-key"\n'
            "ANTHROPIC_API_KEY='fake-anthropic-key'\n"
        ).encode("utf-8")
    )
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        # Track originally absent keys too: the reload route writes os.environ.
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)
    original_read = Path.read_text

    def read_with_windows_default(path, encoding=None, errors=None):
        return original_read(path, encoding=encoding or "cp1252", errors=errors)

    monkeypatch.setattr(Path, "read_text", read_with_windows_default)
    if loader == "router":
        monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
        keys = cloud_router._load_keys()
    else:
        from openjarvis.server import routes

        monkeypatch.setattr(routes, "get_config_dir", lambda: tmp_path)
        cloud = MagicMock()
        cloud.health.return_value = False
        monkeypatch.setattr("openjarvis.engine.cloud.CloudEngine", lambda: cloud)
        request = SimpleNamespace(json=AsyncMock(return_value={}))
        result = await routes.reload_cloud_engine(request)
        assert result["status"] == "no_cloud"
        keys = os.environ

    assert keys["OPENAI_API_KEY"] == "fake-openai-key"
    assert keys["ANTHROPIC_API_KEY"] == "fake-anthropic-key"


@pytest.mark.asyncio
async def test_local_ollama_accepts_scheme_less_ollama_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OLLAMA_HOST in Ollama's own form (no scheme) must still reach Ollama.

    list_local_models() swallows every error, so before the fix this returned
    an empty list with no sign of why.
    """
    import httpx
    import respx

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    assert cloud_router._ollama_host() == "http://127.0.0.1:11434"
    with respx.mock:
        respx.get("http://127.0.0.1:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})
        )
        assert await cloud_router.list_local_models() == ["qwen3.5:9b"]


def _sse(*events: dict) -> str:
    import json

    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


@pytest.mark.asyncio
async def test_stream_cloud_reports_anthropic_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    import respx

    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text("ANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
    body = _sse(
        {"type": "message_start", "message": {"usage": {"input_tokens": 42}}},
        {"type": "content_block_delta", "delta": {"text": "Hi"}},
        {"type": "message_delta", "usage": {"output_tokens": 7}},
    )
    usage: dict[str, int] = {}
    with respx.mock:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, text=body)
        )
        tokens = [
            t
            async for t in cloud_router.stream_cloud(
                "claude-sonnet-5-5", [Message(role="user", content="x")], usage=usage
            )
        ]
    assert tokens == ["Hi"]
    assert usage == {"prompt_tokens": 42, "completion_tokens": 7}


@pytest.mark.asyncio
async def test_stream_cloud_requests_and_reports_openai_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import httpx
    import respx

    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", env_file)
    body = (
        _sse(
            {"choices": [{"delta": {"content": "Hi"}}]},
            # The include_usage chunk has no choices.
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        )
        + "data: [DONE]\n\n"
    )
    usage: dict[str, int] = {}
    with respx.mock:
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, text=body)
        )
        tokens = [
            t
            async for t in cloud_router.stream_cloud(
                "gpt-4o", [Message(role="user", content="x")], usage=usage
            )
        ]
    sent = json.loads(route.calls[0].request.content)
    assert sent["stream_options"] == {"include_usage": True}
    assert tokens == ["Hi"]
    assert usage == {"prompt_tokens": 5, "completion_tokens": 2}


def test_record_cloud_stream_telemetry_publishes_cloud_record() -> None:
    from openjarvis.core.events import EventType
    from openjarvis.core.types import TOKEN_COUNTING_VERSION
    from openjarvis.server.routes import _record_cloud_stream_telemetry

    bus = MagicMock()
    _record_cloud_stream_telemetry(
        bus,
        "claude-sonnet-5-5",
        {"prompt_tokens": 10, "completion_tokens": 4},
        "Hello",
        started_at=100.0,
        ended_at=102.0,
    )
    event_type, payload = bus.publish.call_args.args
    assert event_type == EventType.TELEMETRY_RECORD
    rec = payload["record"]
    assert (rec.model_id, rec.engine) == ("claude-sonnet-5-5", "cloud")
    assert (rec.prompt_tokens, rec.completion_tokens, rec.total_tokens) == (10, 4, 14)
    assert rec.latency_seconds == 2.0
    assert rec.token_counting_version == TOKEN_COUNTING_VERSION

    # A provider that reported no usage still counts, with an estimate.
    bus.reset_mock()
    _record_cloud_stream_telemetry(
        bus, "gpt-4o", {}, "x" * 40, started_at=0.0, ended_at=1.0
    )
    assert bus.publish.call_args.args[1]["record"].completion_tokens == 10


def test_instrumented_engine_forwards_can_serve() -> None:
    from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

    inner = MagicMock()
    inner.can_serve.return_value = False
    assert InstrumentedEngine(inner, MagicMock()).can_serve("gpt-4o") is False
    inner.can_serve.assert_called_once_with("gpt-4o")


@pytest.mark.asyncio
async def test_savings_counts_cloud_in_session_totals_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openjarvis.core.config as core_config
    from openjarvis.core.types import TOKEN_COUNTING_VERSION, TelemetryRecord
    from openjarvis.server import routes
    from openjarvis.telemetry.store import TelemetryStore

    store = TelemetryStore(tmp_path / "telemetry.db")
    for model, engine, prompt, completion in (
        ("llama3:latest", "ollama", 100, 20),
        ("claude-sonnet-5-5", "cloud", 50, 30),
    ):
        store.record(
            TelemetryRecord(
                timestamp=1000.0,
                model_id=model,
                engine=engine,
                prompt_tokens=prompt,
                prompt_tokens_evaluated=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
                token_counting_version=TOKEN_COUNTING_VERSION,
            )
        )
    store.close()
    monkeypatch.setattr(core_config, "DEFAULT_CONFIG_DIR", tmp_path)

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    result = await routes.savings(request)

    # Savings stay local-only...
    assert result["total_calls"] == 1
    assert result["total_completion_tokens"] == 20
    # ...while the session counters include the cloud chat.
    assert result["session_calls"] == 2
    assert result["session_prompt_tokens"] == 150
    assert result["session_completion_tokens"] == 50
