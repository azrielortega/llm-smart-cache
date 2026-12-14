from core.mock_llm import MockClient


def test_mock_message_has_answer_and_token_usage(monkeypatch):
    monkeypatch.setattr("core.mock_llm.time.sleep", lambda _: None)

    message = MockClient().messages.create(
        model="any-model",
        max_tokens=100,
        messages=[{"role": "user", "content": "How do I bake a cake?"}],
    )

    assert "How do I bake a cake?" in message.content[0].text
    assert message.usage.input_tokens > 0
    assert message.usage.output_tokens > 0
