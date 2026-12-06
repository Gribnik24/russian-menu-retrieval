"""Independent release checks against frozen reference artifacts"""

import math
from collections import Counter, defaultdict

from .annotation import automatic_grade, evidence_key
from .calibration import fit_bm25, fit_mode_thresholds
from .evaluation import answers_for, evaluate, grades_for, load_experiment
from .io import queries_from_scenarios, read_json, read_jsonl
from .replay import bm25_rankings, dense_rankings, filter_masks


def same(actual, expected, path="root", *, tolerance=1e-12):
    """Require structural equality, allowing only floating point round-off"""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"Different keys at {path}")
        for key in expected:
            same(actual[key], expected[key], f"{path}/{key}", tolerance=tolerance)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"Different length at {path}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{path}/{i}", tolerance=tolerance)
    elif type(expected) is float:
        if not isinstance(actual, (int, float)) or not math.isclose(
            actual, expected, rel_tol=0, abs_tol=tolerance
        ):
            raise AssertionError(f"Numeric mismatch at {path}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise AssertionError(f"Mismatch at {path}: {actual!r} != {expected!r}")


def verify_annotation(root, experiment):
    scenarios = experiment["scenarios"]["tuning"] | experiment["scenarios"]["test"]
    cards = experiment["cards"]
    variants = Counter(c["dish_id"] for c in cards.values())
    refs = defaultdict(list)
    for row in read_json(root / "data/experiment/review_reference.json"):
        card, scenario = cards[row["menu_item_id"]], scenarios[row["scenario_id"]]
        refs[evidence_key(card, scenario, variants[card["dish_id"]])].append(row)
    checked = 0
    for row in experiment["labels"]:
        if row["origin"] not in (
            "automatic_human_guided_rules",
            "automatic_expanded_pool_after_query_refresh",
            "automatic_expanded_pool_after_category_review",
        ):
            continue
        card, scenario = cards[row["menu_item_id"]], scenarios[row["scenario_id"]]
        result = automatic_grade(
            card, scenario, variants[card["dish_id"]], refs,
            expanded_tuning=row["origin"] != "automatic_human_guided_rules",
        )
        same(result[0], row["grade"], f"annotation/{row['scenario_id']}/{row['menu_item_id']}")
        checked += 1
    return checked


def compare_dense(actual, expected, label, tolerance=2e-6):
    """Accept only score-level round-off ties, and report every identity change.

    Frozen rankings remain the source for the article. Even the historical
    NumPy multiplication can choose another portion at a float32 near-tie
    """
    if len(actual) != len(expected):
        raise AssertionError(f"Different dense ranking count: {label}")
    changes = []
    for row, old in zip(actual, expected):
        comparable = {
            k: v for k, v in row.items() if k != "results" and (k != "target_level" or k in old)
        }
        same(comparable, {k: v for k, v in old.items() if k != "results"}, label)
        if len(row["results"]) != len(old["results"]):
            raise AssertionError(f"Different dense result length: {label}/{row['query_id']}")
        for new_item, old_item in zip(row["results"], old["results"]):
            if new_item["menu_item_id"] == old_item["menu_item_id"]:
                same(new_item, old_item, label, tolerance=tolerance)
            else:
                if abs(new_item["score"] - old_item["score"]) > tolerance:
                    raise AssertionError(f"Dense identity change is not a numerical tie: {label}")
                changes.append(
                    {
                        "system": f"{row['model']}/{row['mode']}",
                        "split": label.split("/")[-1],
                        "query_id": row["query_id"],
                        "rank": new_item["rank"],
                        "frozen_id": old_item["menu_item_id"],
                        "replayed_id": new_item["menu_item_id"],
                        "score_difference": new_item["score"] - old_item["score"],
                    }
                )
    return changes


def verify(root):
    base = root / "data/experiment"
    experiment = load_experiment(root)
    cards = list(experiment["cards"].values())
    queries = {
        split: queries_from_scenarios(scenarios.values())
        for split, scenarios in experiment["scenarios"].items()
    }
    expected = read_json(base / "report.json")
    actual, primary, full = evaluate(experiment)
    for key, value in actual.items():
        same(value, expected[key], key)
    comparison = actual["refusal_threshold_comparison"]
    for system, policies in comparison.items():
        for policy, stats in policies.items():
            # Even the smallest positive float and zero can give different BM25 refusals.
            same(
                stats["threshold"],
                expected["refusal_threshold_comparison"][system][policy]["threshold"],
                f"{system}/{policy}/threshold",
                tolerance=0,
            )
        for key, count in actual["refusals"][system].items():
            same(policies["transferred"][key], count, f"{system}/transferred/{key}")
    same(primary, read_jsonl(base / "primary_per_query.jsonl"), "primary_per_query")
    same(full, read_jsonl(base / "full_match_per_query.jsonl"), "full_match_per_query")
    grid = [r for r in read_jsonl(base / "bm25_grid_tuning.jsonl") if r["mode"] == "A"]
    selection = fit_bm25(
        grid,
        grades_for(experiment, "tuning"),
        experiment["scenarios"]["tuning"],
        experiment["cards"],
    )
    same(selection, expected["bm25_selection"], "bm25_selection")
    thresholds = fit_mode_thresholds(
        experiment["tuning_rankings"], answers_for(experiment, "tuning"), modes="AB"
    )
    same(thresholds, expected["thresholds"], "thresholds")
    cutoffs = {key: value["threshold"] for key, value in thresholds.items()}
    split_grades = {split: grades_for(experiment, split) for split in ("tuning", "test")}
    for row in experiment["rankings"] + experiment["tuning_rankings"]:
        grades = split_grades[
            "tuning" if row["scenario_id"] in experiment["scenarios"]["tuning"] else "test"
        ]
        if any(r["menu_item_id"] not in grades[row["scenario_id"]] for r in row["results"]):
            raise ValueError("Missing top-20 judgment")
        source = f"{row['model']}/{dict(C='A', D='B').get(row['mode'], row['mode'])}"
        same(
            row["refused"],
            not row["results"] or row["results"][0]["score"] < cutoffs[source],
            "refusal",
        )
    masks = {
        split: filter_masks(cards, scenarios) for split, scenarios in experiment["scenarios"].items()
    }
    lexical_count = 0
    for split, key in (("test", "rankings"), ("tuning", "tuning_rankings")):
        rows = bm25_rankings(
            cards,
            queries[split],
            experiment["scenarios"][split],
            masks[split],
            expected["parameters"],
            cutoffs,
        )
        same(rows, [r for r in experiment[key] if r["model"] == "bm25"], f"bm25/{split}")
        lexical_count += len(rows)
    annotation_count = verify_annotation(root, experiment)
    dense_count = 0
    numerical_ties = []
    reranked_test = [r for r in experiment["rankings"] if r["model"] == "bm25"]
    for model in ("minilm", "e5_base", "giga", "qwen"):
        for split, key in (("test", "rankings"), ("tuning", "tuning_rankings")):
            rows = dense_rankings(
                model,
                cards,
                queries[split],
                experiment["scenarios"][split],
                masks[split],
                cutoffs,
                root / "data/vectors" / model,
                split,
            )
            expected_rows = [r for r in experiment[key] if r["model"] == model]
            numerical_ties.extend(compare_dense(rows, expected_rows, f"dense/{model}/{split}"))
            dense_count += len(rows)
            if split == "test":
                reranked_test.extend(rows)
    reranked_report, _, _ = evaluate({**experiment, "rankings": reranked_test})
    same(reranked_report, actual, "replayed_vectors_article_metrics")
    return {
        "status": "passed",
        "ndcg_query_values": len(primary) + len(full),
        "mean_scores": 40,
        "confidence_intervals": sum(
            len(actual[v]["paired_differences"]) for v in ("primary", "full_match_sensitivity")
        ),
        "bm25_rankings_recomputed": lexical_count,
        "dense_rankings_replayed": dense_count,
        "automatic_judgments_recomputed": annotation_count,
        "float32_near_tie_identity_changes": numerical_ties,
        "saved_vector_replay_preserves_article_metrics": True,
        "tuning_selection_and_thresholds_match": True,
        "refusals_match": True,
        "filtered_threshold_comparisons": len(comparison),
    }
