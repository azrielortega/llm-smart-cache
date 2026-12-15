import random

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
        raise ValueError(f"No threshold reaches precision >= {min_precision:.0%} on the tuning half.")
    scores = metrics_at(held_distances, best["threshold"])
    misses = scores["fp"] + scores["tn"]
    return {
        "threshold": best["threshold"],
        "precision": scores["precision"],
        "recall": scores["recall"],
        "false_hit_rate": scores["fp"] / misses if misses else 0.0,
    }


def worst_errors(pairs, distances, count=10):
    rows = [{"a": p["a"], "b": p["b"], "label": p["label"], "distance": d} for p, d in zip(pairs, distances)]
    false_hits = sorted((r for r in rows if r["label"] == "miss"), key=lambda r: r["distance"])
    missed_hits = sorted((r for r in rows if r["label"] == "hit"), key=lambda r: -r["distance"])
    return {"false_hits": false_hits[:count], "missed_hits": missed_hits[:count]}
