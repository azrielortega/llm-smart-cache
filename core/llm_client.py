import logging

import anthropic

from core.config import LLM_MODEL_NAME, LLM_MAX_RETRIES, LLM_TIMEOUT_S

logger = logging.getLogger(__name__)

MAX_TOKENS = 16000


def build_client():
    return anthropic.Anthropic(timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES)


def call_llm(client, user_input, model=None):
    model = model or LLM_MODEL_NAME
    logger.debug("Calling LLM API (model=%s) for: %r", model, user_input)
    try:
        return client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": user_input}],
        )
    except Exception as e:
        raise RuntimeError(f"LLM call failed for model {model!r}: {e}") from e


def answer_text(message):
    return "".join(block.text for block in message.content if block.type == "text")


def get_or_call(cache, client, question):
    cached_answer = cache.query(question)
    if cached_answer is not None:
        return cached_answer, None

    message = call_llm(client, question)
    answer = answer_text(message)
    if message.stop_reason == "end_turn":
        cache.update(question, answer)
    else:
        logger.warning(
            "Answer not stored (stop_reason=%s) for: %r", message.stop_reason, question
        )
    return answer, message
