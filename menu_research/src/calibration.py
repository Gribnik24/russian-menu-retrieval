"""Parameter selection on paired tuning scenarios; no test fitting"""

import math
from collections import defaultdict
from statistics import mean

from .metrics import ndcg_at_5, ranking_cohort


def select_bm25(rows):
    best = max(r["ndcg_at_5"] for r in rows)
    tied = [r for r in rows if abs(r["ndcg_at_5"] - best) <= 1e-12]
    return min(tied, key=lambda r: ((r["k1"], r["b"]) != (1.5, 0.75), r["k1"], r["b"]))


def threshold_rates(rows, threshold):
    grouped = defaultdict(list)
    for row in rows:
        if row["score"] is not None and not math.isfinite(row["score"]):
            raise ValueError("Nonfinite calibration score")
        grouped[row["scenario_id"]].append(row)
    positive, negative = [], []
    for pair in grouped.values():
        if len(pair) != 2 or len({r["has_answer"] for r in pair}) != 1:
            raise ValueError("Both formulations of each scenario must stay paired")
        rate = mean(r["score"] is None or r["score"] < threshold for r in pair)
        (positive if pair[0]["has_answer"] else negative).append(rate)
    if not positive or not negative:
        raise ValueError("Calibration requires both answer-presence classes")
    false_refusal, correct_refusal = mean(positive), mean(negative)
    return {
        "threshold": threshold,
        "balanced_accuracy": ((1 - false_refusal) + correct_refusal) / 2,
        "false_refusal_rate": false_refusal,
        "correct_refusal_rate": correct_refusal,
        "answer_scenarios": len(positive),
        "no_answer_scenarios": len(negative),
    }


def fit_threshold(rows):
    scores = [r["score"] for r in rows if r["score"] is not None]
    if not scores:
        raise ValueError("At least one nonempty ranking is needed to fit a threshold")
    candidates = [min(scores), *sorted({math.nextafter(s, math.inf) for s in scores})]
    results = [threshold_rates(rows, t) for t in candidates]
    best = max(r["balanced_accuracy"] for r in results)
    return min(
        (r for r in results if abs(r["balanced_accuracy"] - best) <= 1e-12),
        key=lambda r: (r["false_refusal_rate"], r["threshold"]),
    )


def fit_bm25(grid, grades, scenarios, cards):
    cohort, excluded = ranking_cohort(grades)
    if not cohort:
        raise ValueError("BM25 selection requires a resolved positive pool")
    scores, parameters = defaultdict(list), {}
    for row in grid:
        sid, key = row["scenario_id"], row["model"]
        if sid not in cohort:
            continue
        scenario = scenarios[sid]
        positions = [r["menu_item_id"] for r in row["results"]]
        target = "position" if scenario["target_level"] == "menu_item" else "dish"
        scores[key, sid].append(ndcg_at_5(positions, cohort[sid], cards, target_level=target))
        parameters[key] = {"candidate": key, "k1": row["k1"], "b": row["b"]}
    if set(scores) != {(key, sid) for key in parameters for sid in cohort} or any(
        len(v) != 2 for v in scores.values()
    ):
        raise ValueError("Grid coverage differs across the paired cohort")
    table = [
        {**config, "ndcg_at_5": mean(mean(scores[key, sid]) for sid in cohort)}
        for key, config in sorted(parameters.items())
    ]
    return {
        "selected": select_bm25(table),
        "grid": table,
        "included": list(cohort),
        "excluded": excluded,
    }


def fit_mode_thresholds(rankings, answers, modes="ABCD"):
    """Fit each requested mode using paired queries with known answer availability"""
    examples = defaultdict(list)
    for row in rankings:
        sid = row["scenario_id"]
        if sid in answers and row["mode"] in modes:
            system = f"{row['model']}/{row['mode']}"
            examples[system].append(
                {
                    "scenario_id": sid,
                    "has_answer": answers[sid],
                    "score": row["results"][0]["score"] if row["results"] else None,
                }
            )
    for system, rows in examples.items():
        if {row["scenario_id"] for row in rows} != answers.keys():
            raise ValueError(f"Incomplete threshold calibration cohort for {system}")
    return {system: fit_threshold(rows) for system, rows in sorted(examples.items())}
