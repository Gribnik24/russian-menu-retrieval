"""Reproduce BM25 and vector rankings for the four search modes"""

from .retrieval import BM25, rank_positions
from .schema import condition_state, render_fields, validate_condition


def ranking_record(model, mode, query, scenario, results, thresholds):
    source = f"{model}/{dict(C='A', D='B').get(mode, mode)}"
    return {
        "model": model,
        "mode": mode,
        "query_id": query["query_id"],
        "scenario_id": scenario["scenario_id"],
        "target_level": scenario["target_level"],
        "results": results,
        "threshold_source": source,
        "refused": not results or results[0]["score"] < thresholds[source],
    }


def filter_masks(cards, scenarios):
    masks = {}
    for sid, scenario in scenarios.items():
        conditions = scenario["hard_filters"]
        if not isinstance(conditions, list):
            raise ValueError("Expected a list of pre-annotated conditions")
        for condition in conditions:
            validate_condition(condition)
        masks[sid] = [
            all(condition_state(card["facts"], condition) is True for condition in conditions)
            for card in cards
        ]
    return masks


def rank(scores, cards, scenario, allowed):
    target = "dish" if scenario["target_level"] == "dish" else "position"
    return rank_positions(scores, cards, target_level=target, allowed=allowed)


def bm25_rankings(cards, queries, scenarios, masks, parameters, thresholds):
    result = []
    for base, filtered in (("A", "C"), ("B", "D")):
        index = BM25([render_fields(card["facts"], base) for card in cards], **parameters)
        for query in queries:
            sid = query["scenario_id"]
            scores = index.score(query["text"])
            scenario = scenarios[sid]
            for mode, allowed in ((base, None), (filtered, masks[sid])):
                positions = rank(scores, cards, scenario, allowed)
                result.append(ranking_record("bm25", mode, query, scenario, positions, thresholds))
    return sorted(result, key=lambda r: (r["model"], r["mode"], r["query_id"]))


def dense_rankings(model, cards, queries, scenarios, masks, thresholds, vector_directory, split):
    """Replay saved embeddings; this does not re-run the neural encoder"""
    import numpy as np

    queries_array = np.load(vector_directory / f"{split}_queries.npy", allow_pickle=False)
    if len(queries_array) != len(queries):
        raise ValueError("Query vectors do not match the declared query order")
    rows = []
    for base, filtered in (("A", "C"), ("B", "D")):
        documents = np.load(vector_directory / f"{base.lower()}.npy", allow_pickle=False)
        for matrix in (queries_array, documents):
            if matrix.ndim != 2 or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
                raise ValueError("Expected a finite float32 vector matrix")
            if not np.allclose(np.linalg.norm(matrix, axis=1), 1, rtol=0, atol=1e-5):
                raise ValueError("Embeddings must be normalized")
        if len(documents) != len(cards) or documents.shape[1] != queries_array.shape[1]:
            raise ValueError("Document/query embedding shapes differ")
        scores = queries_array @ documents.T
        for i, query in enumerate(queries):
            # The reviewed rerun encoded these two queries independently.
            if query["query_id"] in ("N14-b", "S13-a"):
                scores[i] = queries_array[i] @ documents.T
            sid = query["scenario_id"]
            scenario = scenarios[sid]
            for mode, allowed in ((base, None), (filtered, masks[sid])):
                positions = rank(scores[i], cards, scenario, allowed)
                rows.append(ranking_record(model, mode, query, scenario, positions, thresholds))
    return sorted(rows, key=lambda r: (r["model"], r["mode"], r["query_id"]))
