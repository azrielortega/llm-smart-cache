import pytest

from eval.cache_effectiveness import held_out_scores, split_pairs, worst_errors


def make_pairs(n):
    return [{"a": f"a{i}", "b": f"b{i}", "label": "hit" if i % 2 else "miss"} for i in range(n)]


def test_split_halves_are_equal_disjoint_and_cover_all():
    pairs = make_pairs(20)
    first, second = split_pairs(pairs, seed=1)
    assert len(first) == len(second) == 10
    firsts = {p["a"] for p in first}
    seconds = {p["a"] for p in second}
    assert not firsts & seconds
    assert firsts | seconds == {p["a"] for p in pairs}


def test_split_is_the_same_every_run():
    pairs = make_pairs(20)
    assert split_pairs(pairs, seed=1) == split_pairs(pairs, seed=1)


def test_held_out_scores_tune_on_first_and_score_on_second():
    tune = [(0.1, True), (0.2, True), (0.5, False), (0.6, False)]
    held = [(0.1, True), (0.4, True), (0.15, False), (0.7, False)]
    scores = held_out_scores(tune, held, min_precision=1.0)
    assert 0.2 < scores["threshold"] <= 0.5
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(1.0)
    assert scores["false_hit_rate"] == pytest.approx(0.5)


def test_worst_errors_orders_worst_first_and_limits():
    pairs = [{"a": str(i), "b": "x", "label": "miss" if i < 3 else "hit"} for i in range(6)]
    distances = [0.3, 0.1, 0.2, 0.9, 0.5, 0.7]
    errors = worst_errors(pairs, distances, count=2)
    assert [e["distance"] for e in errors["false_hits"]] == [0.1, 0.2]
    assert [e["distance"] for e in errors["missed_hits"]] == [0.9, 0.7]
    assert errors["false_hits"][0]["a"] == "1"
