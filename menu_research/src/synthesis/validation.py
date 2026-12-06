"""Check quantities, relationships, source overlap and schema invariants"""

from __future__ import annotations

import json
import re
from collections import Counter
from decimal import Decimal

from .common import norm, words
from .constants import N_DISHES, N_ITEMS, SEED


def validate(tables, original, provenance, features):
    dishes, items = (tables["dishes"], tables["menu_items"])
    assert len(dishes) == N_DISHES and len(items) == N_ITEMS
    category_ids = {row["id"] for row in tables["categories"]}
    assert len(category_ids) == 13
    assert {row["category_id"] for row in dishes} == category_ids, (
        "Пустые категории не входят в корпус"
    )
    old_names = {norm(row["name"]) for row in original["dishes"]}
    old_texts = {
        norm(row["description"])
        for row in original["dishes"]
        if row["description"] not in ("", "NULL")
    }
    names = [norm(row["name"]) for row in dishes]
    assert len(set(names)) == N_DISHES and (not set(names) & old_names)
    assert not {norm(row["description"]) for row in dishes if row["description"]} & old_texts
    old_ngrams = {
        tuple(tokens[i : i + 8])
        for text in old_texts
        for tokens in [text.split()]
        for i in range(len(tokens) - 7)
    }
    overlap = []
    for row in dishes:
        assert len(row["name"]) <= 255
        assert not re.search("[a-zA-Z]", row["name"] + (row["description"] or ""))
        tokens = words(row["description"] or "")
        if any((tuple(tokens[i : i + 8]) in old_ngrams for i in range(len(tokens) - 7))):
            overlap.append(row["id"])
    assert not overlap, f"Общие фрагменты из 8 слов с исходником: {overlap}"
    assert len({(row["dish_id"], row["variant_description"]) for row in items}) == N_ITEMS
    dish_ids = {dish["id"] for dish in dishes}
    assert len(dish_ids) == N_DISHES
    assert len({row["id"] for row in items}) == N_ITEMS
    assert all(row["dish_id"] in dish_ids for row in items)
    mass_errors = []
    for row in items:
        assert Decimal(row["delivery_price"]) > 0
        assert Decimal(row["pickup_price"]) == (
            Decimal(row["delivery_price"]) * Decimal("0.8")
        ).quantize(Decimal("0.01"))
        detail = json.loads(row["weight_detail"])
        assert isinstance(detail, list) and all((isinstance(x, str) for x in detail))
        if row["weight"] and detail:
            total = int(re.search("\\d+", row["weight"])[0])
            amount = sum((int(re.search(": (\\d+)", part)[1]) for part in detail))
            if total != amount:
                mass_errors.append(row["id"])
    assert not mass_errors
    assert len(provenance) == N_DISHES and len(features) == N_ITEMS
    groups = Counter((row["dish_id"] for row in items))
    source_counts = Counter((row["source_dataset"] for row in provenance))
    return {
        "status": "passed",
        "counts": {key: len(value) for key, value in tables.items()},
        "unique_normalized_dish_names": len(set(names)),
        "copied_original_names": 0,
        "copied_original_descriptions": 0,
        "original_description_8gram_overlap": overlap,
        "invalid_foreign_keys": 0,
        "duplicate_dish_variant_pairs": 0,
        "weight_sum_errors": mass_errors,
        "variant_group_sizes": dict(Counter(groups.values())),
        "source_dish_counts": dict(source_counts),
        "category_dish_counts": dict(Counter((row["category_id"] for row in dishes))),
        "missing_descriptions": sum((row["description"] is None for row in dishes)),
        "missing_weight": sum((row["weight"] is None for row in items)),
        "empty_weight_detail": sum((json.loads(row["weight_detail"]) == [] for row in items)),
        "missing_weight_and_detail": sum(
            (row["weight"] is None and json.loads(row["weight_detail"]) == [] for row in items)
        ),
        "variant_true_count": sum((row["variant"] for row in items)),
        "seed": SEED,
    }
