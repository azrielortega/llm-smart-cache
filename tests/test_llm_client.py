import logging
from types import SimpleNamespace

import pytest

from core.cache_logic import SmartCache
from core.config import LLM_MAX_RETRIES, LLM_TIMEOUT_S
from core.llm_client import MAX_TOKENS, answer_text, build_client, call_llm, get_or_call
from core.mock_llm import MockClient


@pytest.fixture
def cache(tmp_path, fake_embedder):
    return SmartCache(
        embedder=fake_embedder(),
        cache_dir=str(tmp_path / "cache"),
        max_distance=0.05,
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("core.mock_llm.time.sleep", lambda _: None)
    return MockClient()


def test_miss_calls_llm_and_caches_answer(cache, client):
    answer, message = get_or_call(cache, client, "How to bake a cake?")

    assert message is not None
    assert answer == message.content[0].text
    assert cache.query("How to bake a cake?") == answer


def test_hit_returns_cached_answer_without_llm_call(cache, client):
    cache.update("How to bake a cake?", "Preheat the oven to 350F.")

    answer, message = get_or_call(cache, client, "How to bake a cake?")

    assert message is None
    assert answer == "Preheat the oven to 350F."


def test_refusal_with_no_text_is_not_cached(cache, client, monkeypatch):
    refusal = SimpleNamespace(content=[], stop_reason="refusal")
    monkeypatch.setattr("core.llm_client.call_llm", lambda *_: refusal)

    get_or_call(cache, client, "How to bake a cake?")
    answer, message = get_or_call(cache, client, "How to bake a cake?")

    assert answer == ""
    assert message is refusal
    assert cache.db.index.ntotal == 0


def test_answer_text_skips_thinking_blocks():
    message = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Preheat "),
            SimpleNamespace(type="text", text="the oven."),
        ],
    )
    assert answer_text(message) == "Preheat the oven."


def fake_client(create):
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_build_client_uses_configured_timeout_and_retries(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = build_client()
    assert client.timeout == LLM_TIMEOUT_S
    assert client.max_retries == LLM_MAX_RETRIES


def test_call_llm_defaults_to_configured_model(monkeypatch):
    monkeypatch.setattr("core.llm_client.LLM_MODEL_NAME", "configured-model")
    calls = []
    client = fake_client(lambda **kwargs: calls.append(kwargs) or "completion")

    assert call_llm(client, "Hello?") == "completion"
    assert calls == [{
        "model": "configured-model",
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": "Hello?"}],
    }]


def test_call_llm_wraps_client_errors():
    def broken_create(**kwargs):
        raise ConnectionError("network down")

    with pytest.raises(RuntimeError, match="LLM call failed for model 'some-model'"):
        call_llm(fake_client(broken_create), "Hello?", model="some-model")


def text_message(stop_reason):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text="Partial answer.")],
    )


def test_end_turn_miss_is_stored_and_then_hits(cache, client, monkeypatch):
    calls = []
    message = text_message("end_turn")
    monkeypatch.setattr("core.llm_client.call_llm", lambda *_: calls.append(1) or message)

    get_or_call(cache, client, "How to bake a cake?")
    answer, second_message = get_or_call(cache, client, "How to bake a cake?")

    assert answer == "Partial answer."
    assert second_message is None
    assert len(calls) == 1
    assert cache.db.index.ntotal == 1


@pytest.mark.parametrize(
    "stop_reason",
    ["max_tokens", "refusal", "model_context_window_exceeded", "something_new"],
)
def test_non_end_turn_miss_is_not_stored(cache, client, monkeypatch, stop_reason):
    calls = []
    message = text_message(stop_reason)
    monkeypatch.setattr("core.llm_client.call_llm", lambda *_: calls.append(1) or message)

    answer, returned = get_or_call(cache, client, "How to bake a cake?")
    assert answer == "Partial answer."
    assert returned is message
    assert cache.db.index.ntotal == 0

    get_or_call(cache, client, "How to bake a cake?")
    assert len(calls) == 2


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_not_stored_answer_logs_one_warning(cache, client, monkeypatch, caplog, stop_reason):
    monkeypatch.setattr("core.llm_client.call_llm", lambda *_: text_message(stop_reason))

    with caplog.at_level(logging.WARNING, logger="core.llm_client"):
        get_or_call(cache, client, "How to bake a cake?")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert stop_reason in warnings[0].getMessage()
    assert "How to bake a cake?" in warnings[0].getMessage()


def test_end_turn_logs_no_warning(cache, client, monkeypatch, caplog):
    monkeypatch.setattr("core.llm_client.call_llm", lambda *_: text_message("end_turn"))

    with caplog.at_level(logging.WARNING, logger="core.llm_client"):
        get_or_call(cache, client, "How to bake a cake?")

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
