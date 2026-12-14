import logging
import os

from openai import OpenAI

from core.config import LLM_MODEL_NAME, LLM_MAX_RETRIES, LLM_TIMEOUT_S

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

def build_client():
    api_key = os.getenv("OPENROUTER_KEY")
    if not api_key:
        raise ValueError("API KEY not found! Set OPENROUTER_KEY in your .env file.")
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        timeout=LLM_TIMEOUT_S,
        max_retries=LLM_MAX_RETRIES
        )


def call_llm(client, user_input, model=None):
    model = model or LLM_MODEL_NAME
    logger.debug("Calling LLM API (model=%s) for: %r", model, user_input)
    try:
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": user_input}],
        )
    except Exception as e:
        raise RuntimeError(f"LLM call failed for model {model!r}: {e}") from e


def get_or_call(cache, client, question):
    cached_answer = cache.query(question)
    if cached_answer is not None:
        return cached_answer, None

    completion = call_llm(client, question)
    answer = completion.choices[0].message.content
    cache.update(question, answer)
    return answer, completion
