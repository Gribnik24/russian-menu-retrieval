"""Evaluate saved rankings, averaging both queries within each scenario"""

from collections import Counter, defaultdict
from statistics import mean

from .calibration import fit_mode_thresholds
from .io import read_json, read_jsonl
from .metrics import ndcg_at_5, paired_interval, ranking_cohort
from .schema import cards_from_tables

MODELS = ("minilm", "e5_base", "giga", "qwen", "bm25")
SYSTEMS = {f"{model}/{mode}" for model in MODELS for mode in "ABCD"}
PAIRS = (("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"))


def load_experiment(root):
    """Load a portable release; keep expected results separate from computations"""
    base = root / "data/experiment"
    cards = cards_from_tables(root / "data/corpus")
    cards_by_id = {row["menu_item_id"]: row for row in cards}
    if len(cards_by_id) != len(cards):
        raise ValueError("Duplicate menu item ID in the corpus")
    labels = read_jsonl(base / "judgments.jsonl")
    scenarios = {
        split: {r["scenario_id"]: r for r in read_jsonl(base / f"{split}_scenarios.jsonl")}
        for split in ("tuning", "test")
    }
    if set(scenarios["tuning"]) & set(scenarios["test"]):
        raise ValueError("Tuning and test scenarios overlap")
    keys = [(r["scenario_id"], r["menu_item_id"]) for r in labels]
    if len(keys) != len(set(keys)) or any(
        type(r["grade"]) is not int or r["grade"] not in (0, 1, 2) for r in labels
    ):
        raise ValueError("Duplicate or unresolved judgments")
    return {
        "cards": cards_by_id,
        "labels": labels,
        "scenarios": scenarios,
        "rankings": read_jsonl(base / "rankings.jsonl"),
        "tuning_rankings": read_jsonl(base / "tuning_rankings.jsonl"),
        "availability": read_json(base / "availability.json"),
        "public_ids": read_json(base / "scenario_ids.json"),
    }


def grades_for(experiment, split):
    grades = {sid: {} for sid in experiment["scenarios"][split]}
    for row in experiment["labels"]:
        if row["split"] == split:
            grades[row["scenario_id"]][row["menu_item_id"]] = row["grade"]
    return grades


def answers_for(experiment, split):
    return {
        row["scenario_id"]: row["state"] == "Да"
        for row in experiment["availability"]
        if row["scenario_id"] in experiment["scenarios"][split]
        and row["state"] != "Недостаточно сведений"
    }


def score_view(rankings, grades, cards, scenarios, public_ids):
    cohort, excluded = ranking_cohort(grades)
    grouped, seen, per_query = defaultdict(list), set(), []
    for row in rankings:
        system, sid = f"{row['model']}/{row['mode']}", row["scenario_id"]
        key = system, row["query_id"]
        if key in seen:
            raise ValueError(f"Duplicate ranking: {key}")
        seen.add(key)
        if sid not in cohort:
            continue
        positions = [item["menu_item_id"] for item in row["results"]]
        if any(pid not in grades[sid] for pid in positions):
            raise ValueError(f"Unjudged result in {key}")
        target = "dish" if scenarios[sid]["target_level"] == "dish" else "position"
        value = ndcg_at_5(positions, cohort[sid], cards, target_level=target)
        grouped[system, sid].append(value)
        per_query.append(
            {
                "system": system,
                "scenario_id": sid,
                "scenario": public_ids[sid],
                "query_id": row["query_id"],
                "ndcg_at_5": value,
            }
        )
    expected = {(system, sid) for system in SYSTEMS for sid in cohort}
    if not cohort or set(grouped) != expected or any(len(v) != 2 for v in grouped.values()):
        raise ValueError("All systems must cover the same paired scenario cohort")
    scores = {
        system: {sid: mean(grouped[system, sid]) for sid in cohort} for system in sorted(SYSTEMS)
    }
    intervals = {
        f"{model}/{a}-{b}": paired_interval(
            [scores[f"{model}/{a}"][sid] - scores[f"{model}/{b}"][sid] for sid in cohort]
        )
        for model in MODELS
        for a, b in PAIRS
    }
    intervals["giga/C-bm25/C"] = paired_interval(
        [scores["giga/C"][sid] - scores["bm25/C"][sid] for sid in cohort]
    )
    report = {
        "included_scenarios": [public_ids[sid] for sid in cohort],
        "excluded_scenarios": {public_ids[sid]: reason for sid, reason in excluded.items()},
        "included_by_target": dict(Counter(scenarios[sid]["target_level"] for sid in cohort)),
        "included_by_group": dict(Counter(scenarios[sid]["group"] for sid in cohort)),
        "systems": {system: {"ndcg_at_5": mean(v.values())} for system, v in scores.items()},
        "paired_differences": intervals,
    }
    return report, per_query, scores


def refusals(rankings, answers, *, cutoffs=None):
    grouped = defaultdict(list)
    for row in rankings:
        if row["scenario_id"] in answers:
            system = f"{row['model']}/{row['mode']}"
            if cutoffs is not None:
                refused = not row["results"] or row["results"][0]["score"] < cutoffs[system]
                row = {**row, "refused": refused}
            grouped[system, row["scenario_id"]].append(row)
    if set(grouped) != {(system, sid) for system in SYSTEMS for sid in answers} or any(
        len(v) != 2 for v in grouped.values()
    ):
        raise ValueError("Incomplete refusal cohort")
    result = {}
    for system in sorted(SYSTEMS):
        positive = [r for sid, answer in answers.items() if answer for r in grouped[system, sid]]
        negative = [
            r for sid, answer in answers.items() if not answer for r in grouped[system, sid]
        ]
        result[system] = {
            "false_refusals": sum(r["refused"] for r in positive),
            "correct_refusals": sum(r["refused"] for r in negative),
            "raw_false_refusals": sum(not r["results"] for r in positive),
            "raw_correct_refusals": sum(not r["results"] for r in negative),
            "answer_formulations": len(positive),
            "no_answer_formulations": len(negative),
        }
    return result


def compare_refusal_thresholds(experiment):
    """Compare two thresholds on the same filtered test ranking for each query"""
    tuning_answers = answers_for(experiment, "tuning")
    fitted = fit_mode_thresholds(experiment["tuning_rankings"], tuning_answers)
    separate = {system: result["threshold"] for system, result in fitted.items()}
    transferred = separate.copy()
    for model in MODELS:
        transferred[f"{model}/C"] = separate[f"{model}/A"]
        transferred[f"{model}/D"] = separate[f"{model}/B"]

    test_answers = answers_for(experiment, "test")
    comparison = {system: {} for system in sorted(SYSTEMS) if system.endswith(("/C", "/D"))}
    for policy, cutoffs in (("transferred", transferred), ("separate", separate)):
        counts = refusals(experiment["rankings"], test_answers, cutoffs=cutoffs)
        for system, row in comparison.items():
            stats = counts[system]
            answer_rate = 1 - stats["false_refusals"] / stats["answer_formulations"]
            refusal_rate = stats["correct_refusals"] / stats["no_answer_formulations"]
            row[policy] = {
                "threshold": cutoffs[system],
                **stats,
                "balanced_accuracy": (answer_rate + refusal_rate) / 2,
            }
    return comparison


def evaluate(experiment):
    grades = grades_for(experiment, "test")
    args = (experiment["cards"], experiment["scenarios"]["test"], experiment["public_ids"])
    primary, per_query, scores = score_view(experiment["rankings"], grades, *args)
    full_grades = {
        sid: {pid: 2 if g == 2 else 0 for pid, g in gg.items()} for sid, gg in grades.items()
    }
    full, full_query, full_scores = score_view(experiment["rankings"], full_grades, *args)
    common = list(full_scores["bm25/A"])
    return (
        {
            "primary": primary,
            "full_match_sensitivity": full,
            "graded_on_full_match_cohort": {
                system: mean(v[sid] for sid in common) for system, v in scores.items()
            },
            "refusals": refusals(experiment["rankings"], answers_for(experiment, "test")),
            "refusal_threshold_comparison": compare_refusal_thresholds(experiment),
        },
        per_query,
        full_query,
    )
