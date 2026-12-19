import hashlib
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if "sentence_transformers" not in sys.modules:
    try:
        import sentence_transformers  # noqa: F401, E402  (probe; stubbed below if missing)
    except ImportError:
        stub = types.ModuleType("sentence_transformers")
        stub.SentenceTransformer = None
        sys.modules["sentence_transformers"] = stub

from core.embedder import Embedder  # noqa: E402  (must come after the stub above)


class FakeSentenceTransformer:
    def __init__(self, model_name, dimension=384):
        self.model_name = model_name
        self.dimension = dimension

    def get_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
            rng = np.random.RandomState(seed)
            vectors.append(rng.rand(self.dimension).astype("float32"))
        return np.array(vectors)


class FakeEmbedder(Embedder):
    def __init__(self, model_name="fake-model", dimension=384):
        self.model_name = model_name
        self.model = FakeSentenceTransformer(model_name, dimension)
        self.dimension = dimension


@pytest.fixture
def fake_embedder():
    return FakeEmbedder


@pytest.fixture
def fake_sentence_transformer(monkeypatch):
    monkeypatch.setattr("core.embedder.SentenceTransformer", FakeSentenceTransformer)
    return FakeSentenceTransformer
