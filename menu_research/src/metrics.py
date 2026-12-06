"""Pooled nDCG with returned-portion grading and scenario bootstrap intervals"""

import math


def ndcg_at_5(position_ids, grades, cards, *, target_level, has_answer=True):
    if target_level not in ("dish", "position") or len(position_ids) != len(set(position_ids)):
        raise ValueError("Invalid target or duplicate ranked positions")
    if any(pid not in cards or pid not in grades for pid in position_ids[:10]):
        raise ValueError("Missing top-10 judgment or canonical position")
    if any(type(g) not in (int, float) or g not in (0, 1, 2) for g in grades.values()):
        raise ValueError("Unresolved grades cannot enter the pooled ideal or top-10 evaluation")
    if target_level == "dish" and len({cards[pid]["dish_id"] for pid in position_ids}) != len(
        position_ids
    ):
        raise ValueError(
            "Dish ranking must already be deduplicated; never replace its chosen variant"
        )
    ideal_by_entity = {}
    for pid, grade in grades.items():
        if pid not in cards:
            raise ValueError("Unknown canonical position in judgments")
        entity = cards[pid]["dish_id"] if target_level == "dish" else pid
        ideal_by_entity[entity] = max(grade, ideal_by_entity.get(entity, 0))

    def dcg(values):
        return sum(grade / math.log2(position + 1) for position, grade in enumerate(values, start=1))

    idcg = dcg(sorted(ideal_by_entity.values(), reverse=True)[:5])
    if has_answer and idcg <= 0:
        raise ValueError("Answer-present scenario has no known positive pooled label")
    if not has_answer and idcg > 0:
        raise ValueError("No-answer declaration contradicts positive relevance labels")
    return dcg(grades[pid] for pid in position_ids[:5]) / idcg if has_answer else None


def paired_interval(differences, *, resamples=10000, seed=20261101):
    import numpy as np

    values = np.asarray(differences, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("No finite paired scenario differences")
    rng = np.random.default_rng(seed)
    distribution = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return {
        "scenario_count": len(values),
        "mean_difference": float(values.mean()),
        "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
        "ci95": [float(x) for x in np.percentile(distribution, [2.5, 97.5])],
        "unit": "whole_scenario",
        "resamples": resamples,
        "seed": seed,
        "formal_p_value": None,
    }


def ranking_cohort(grades):
    selected, excluded = {}, {}
    for sid, labels in sorted(grades.items()):
        if any(grade not in (0, 1, 2) for grade in labels.values()):
            excluded[sid] = "unresolved_grade_under_this_rubric"
        elif not any(grade > 0 for grade in labels.values()):
            excluded[sid] = "no_positive_pooled_judgment"
        else:
            selected[sid] = labels
    return selected, excluded
