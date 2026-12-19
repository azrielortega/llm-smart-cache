from types import SimpleNamespace

import pytest

from benchmark import failed_indices


def results(n):
    return [SimpleNamespace(failed=False) for _ in range(n)]


def test_failed_indices_raises_on_different_lengths():
    with pytest.raises(ValueError):
        failed_indices(results(1), results(2))
