import os

from dotenv import load_dotenv

load_dotenv()


def _get_float(name, default, positive=False):
    value = os.getenv(name)
    if value is None:
        return default
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"Env var {name}={value!r} is not a valid float") from None

    if positive and number <= 0:
        raise ValueError(f"Env var {name}={value!r} must be greater than 0")

    return number

def _get_int(name, default, non_negative=False):
    value = os.getenv(name)
    if value is None:
        return default
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"Env var {name}={value!r} is not a valid integer") from None

    if non_negative and number < 0:
        raise ValueError(f"Env var {name}={value!r} must be 0 or greater")

    return number


EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
CACHE_MAX_DISTANCE = _get_float("CACHE_MAX_DISTANCE", 0.25)
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "claude-haiku-5-5")
LLM_TIMEOUT_S = _get_float("LLM_TIMEOUT_S", 30, positive=True)
LLM_MAX_RETRIES = _get_int("LLM_MAX_RETRIES", 3, non_negative=True)
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

LLM_PROMPT_COST_PER_1K = _get_float("LLM_PROMPT_COST_PER_1K", 0.0001)
LLM_COMPLETION_COST_PER_1K = _get_float("LLM_COMPLETION_COST_PER_1K", 0.0005)
