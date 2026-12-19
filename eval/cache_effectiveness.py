import random
import tempfile

from core.cache_logic import SmartCache
from core.config import CACHE_MAX_DISTANCE
from eval.tune_threshold import metrics_at, recommend, sweep

SEED = 0


def split_pairs(pairs, seed=SEED):
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    half = len(shuffled) // 2
    return shuffled[:half], shuffled[half:2 * half]


def held_out_scores(tune_distances, held_distances, min_precision=0.95):
    best = recommend(sweep(tune_distances), min_precision)
    if best is None:
        raise ValueError(
            f"No threshold reaches precision >= {min_precision:.0%} on the tuning half."
        )
    scores = metrics_at(held_distances, best["threshold"])
    misses = scores["fp"] + scores["tn"]
    return {
        "threshold": best["threshold"],
        "precision": scores["precision"],
        "recall": scores["recall"],
        "false_hit_rate": scores["fp"] / misses if misses else 0.0,
    }


def worst_errors(pairs, distances, count=10):
    rows = [
        {"a": p["a"], "b": p["b"], "label": p["label"], "distance": d}
        for p, d in zip(pairs, distances, strict=True)
    ]
    false_hits = sorted((r for r in rows if r["label"] == "miss"), key=lambda r: r["distance"])
    missed_hits = sorted((r for r in rows if r["label"] == "hit"), key=lambda r: -r["distance"])
    return {"false_hits": false_hits[:count], "missed_hits": missed_hits[:count]}


SIZES = (50, 100, 200, 400)


def lookup_outcomes(embedder, pairs, n, max_distance=CACHE_MAX_DISTANCE, search_k=5):
    counts = {"correct_hits": 0, "wrong_hits": 0, "correct_misses": 0, "missed_paraphrases": 0}
    should_miss = 0
    with tempfile.TemporaryDirectory() as cache_dir:
        cache = SmartCache(embedder=embedder, cache_dir=cache_dir, max_distance=max_distance,
                           search_k=search_k, max_size=max(len(pairs), 1000), save_every=0)
        for i, p in enumerate(pairs[:n]):
            cache.update(p["a"], str(i))
        for i, p in enumerate(pairs):
            answer = cache.query(p["b"])
            stored = i < n
            if p["label"] == "hit" and stored:
                if answer == str(i):
                    counts["correct_hits"] += 1
                elif answer is None:
                    counts["missed_paraphrases"] += 1
                else:
                    counts["wrong_hits"] += 1
            else:
                should_miss += 1
                counts["correct_misses" if answer is None else "wrong_hits"] += 1
    hits = counts["correct_hits"] + counts["wrong_hits"]
    should_hit = counts["correct_hits"] + counts["missed_paraphrases"]
    return {
        "n": n,
        **counts,
        "precision": counts["correct_hits"] / hits if hits else 0.0,
        "recall": counts["correct_hits"] / should_hit if should_hit else 0.0,
        "false_hit_rate": counts["wrong_hits"] / should_miss if should_miss else 0.0,
    }


def lookup_sweep(embedder, pairs, sizes=SIZES, **kwargs):
    return [lookup_outcomes(embedder, pairs, n, **kwargs) for n in sizes]


def label_queries(groups):
    return [i > 0 for group in groups for i in range(len(group))]


def hit_correctness(results, should_hit):
    counts = {"correct_hits": 0, "wrong_hits": 0, "correct_misses": 0, "missed_paraphrases": 0}
    for result, expected in zip(results, should_hit, strict=True):
        if result.hit:
            counts["correct_hits" if expected else "wrong_hits"] += 1
        else:
            counts["missed_paraphrases" if expected else "correct_misses"] += 1
    return counts
