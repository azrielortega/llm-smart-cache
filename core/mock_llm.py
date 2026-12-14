import random
import time
from types import SimpleNamespace


class MockClient:
    class _Messages:
        def create(self, model, max_tokens, messages):
            time.sleep(random.uniform(0.3, 0.8))
            question = messages[0]["content"]
            answer = f"[mock answer to: {question}]"
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=answer)],
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=max(1, len(question.split())),
                    output_tokens=max(1, len(answer.split())),
                ),
            )

    def __init__(self):
        self.messages = MockClient._Messages()
