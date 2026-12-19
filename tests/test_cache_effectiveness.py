import tempfile

import pytest

from benchmark import QUERIES, QUERY_GROUPS, CallResult, run_cached
from core.cache_logic import SmartCache
from core.mock_llm import MockClient
from eval.cache_effectiveness import (
    held_out_scores,
    hit_correctness,
    label_queries,
    lookup_outcomes,
    lookup_sweep,
    split_pairs,
    worst_errors,
)
from tests.conftest import FakeEmbedder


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


def pair(a, b, label):
    return {"a": a, "b": b, "label": label}


def run(pairs, n=None, **kwargs):
    return lookup_outcomes(FakeEmbedder(), pairs, n if n is not None else len(pairs), **kwargs)


def test_every_lookup_gets_exactly_one_outcome():
    pairs = [
        pair("q0", "q0", "hit"),
        pair("q1", "far1", "hit"),
        pair("q2", "q0", "hit"),
        pair("q3", "far3", "miss"),
        pair("q4", "q4", "miss"),
    ]
    result = run(pairs)
    assert result["correct_hits"] == 1
    assert result["missed_paraphrases"] == 1
    assert result["wrong_hits"] == 2
    assert result["correct_misses"] == 1
    outcomes = ("correct_hits", "wrong_hits", "correct_misses", "missed_paraphrases")
    assert sum(result[k] for k in outcomes) == len(pairs)


def test_hit_pair_whose_a_is_not_stored_is_correct_miss_or_wrong_hit():
    pairs = [
        pair("q0", "far0", "miss"),
        pair("q1", "far1", "hit"),
        pair("q2", "q0", "hit"),
    ]
    result = run(pairs, n=1)
    assert result["correct_misses"] == 2
    assert result["wrong_hits"] == 1
    assert result["correct_hits"] == 0
    assert result["missed_paraphrases"] == 0


def test_result_reports_precision_recall_and_false_hit_rate():
    pairs = [
        pair("q0", "q0", "hit"),
        pair("q1", "far1", "hit"),
        pair("q2", "q2", "miss"),
        pair("q3", "far3", "miss"),
    ]
    result = run(pairs)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["false_hit_rate"] == pytest.approx(0.5)


def test_sweep_returns_one_result_per_size():
    pairs = [pair(f"q{i}", f"q{i}", "hit") for i in range(4)]
    results = lookup_sweep(FakeEmbedder(), pairs, sizes=(2, 4))
    assert [r["n"] for r in results] == [2, 4]
    assert results[0]["correct_misses"] == 2
    assert results[1]["correct_hits"] == 4


def test_labeling_marks_first_of_each_group_should_miss_and_rest_should_hit():
    groups = [["a0", "a1", "a2"], ["b0"], ["c0", "c1"]]
    assert label_queries(groups) == [False, True, True, False, False, True]


def test_labels_cover_every_benchmark_query():
    assert len(label_queries(QUERY_GROUPS)) == len(QUERIES)


def test_hit_correctness_counts_each_outcome():
    labels = [False, True, True, False]
    results = [
        CallResult(latency=0, hit=False),
        CallResult(latency=0, hit=True),
        CallResult(latency=0, hit=False),
        CallResult(latency=0, hit=True),
    ]
    assert hit_correctness(results, labels) == {
        "correct_hits": 1,
        "wrong_hits": 1,
        "correct_misses": 1,
        "missed_paraphrases": 1,
    }


def test_hit_correctness_of_a_real_cached_pass_with_mock_client(monkeypatch):
    monkeypatch.setattr("core.mock_llm.time.sleep", lambda s: None)
    groups = [["x one", "x one"], ["y two"]]
    queries = [q for g in groups for q in g]
    with tempfile.TemporaryDirectory() as cache_dir:
        cache = SmartCache(embedder=FakeEmbedder(), cache_dir=cache_dir, save_every=0)
        results = run_cached(MockClient(), cache, queries)
    assert hit_correctness(results, label_queries(groups)) == {
        "correct_hits": 1,
        "wrong_hits": 0,
        "correct_misses": 2,
        "missed_paraphrases": 0,
    }


def test_worst_errors_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        worst_errors([pair("a", "b", "hit")], [0.1, 0.2])


def test_hit_correctness_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        hit_correctness([CallResult(latency=0, hit=True)], [True, False])
