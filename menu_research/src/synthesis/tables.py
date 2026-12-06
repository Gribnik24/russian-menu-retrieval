"""Generate menu tables with portions, prices and missing values"""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal

from .common import norm
from .constants import CATEGORIES, N_ITEMS, RANGES, URLS


def component_label(recipe):
    name = norm(recipe["name"])
    text = " ".join((norm(value) for value in recipe["ingredients"]))
    protein = next(
        (
            label
            for pattern, label in [
                ("говяд|телят", "говядины"),
                ("свин", "свинины"),
                ("баран", "баранины"),
                ("индей", "индейки"),
                ("куриц|курин", "курицы"),
                ("утин|утк", "утки"),
                ("кревет", "креветок"),
                ("кальмар", "кальмара"),
                ("рыб|лосос|семг|горбуш|треск|судак|форел", "рыбы"),
            ]
            if re.search(pattern, text)
        ),
        None,
    )
    dish_type = next(
        (
            label
            for pattern, label in [
                ("шашлы|кебаб|люля", "шашлычки"),
                ("стейк", "стейк"),
                ("котлет", "котлеты"),
                ("плов|бирьяни", "плов"),
                ("пельмен|вареник", "пельмени"),
                ("рагу|карри", "рагу"),
                ("лапша|паста|макарон", "лапша"),
                ("запеканк|гратен", "запеканка"),
                ("грил|барбекю", "гриль"),
            ]
            if re.search(pattern, name)
        ),
        "горячее",
    )
    return dish_type + (" из " + protein if protein else " с овощами")


def weighted_select(recipes, n, profile, size, rng, excluded=()):
    candidates = []
    for recipe in recipes:
        if recipe["id"] in excluded:
            continue
        stats = profile["by_category"][str(recipe["category_id"])]
        count = stats["group_sizes"].get(size, 0)
        if count:
            weight = count / stats["dish_count"]
            candidates.append((rng.random() ** (1 / weight), recipe["id"]))
    selected = {did for _, did in sorted(candidates, reverse=True)[:n]}
    assert len(selected) == n, (size, len(selected), n)
    return selected


def portion_fields(price, amount, parts, unit, variant, *, scale, show_weight, show_parts, values):
    """Build the final price, total weight and component list for one serving"""
    price_scale, weight_scale = scale
    delivery = (price * price_scale).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    if variant == "Подача без гарнира":
        delivery *= Decimal("0.90")
    if "delivery_price" in values:
        delivery = Decimal(values["delivery_price"])

    def scaled(quantity):
        return int((quantity * weight_scale).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    components = [(label, scaled(quantity)) for label, quantity in parts] if show_parts else []
    total = sum(quantity for _, quantity in components) if components else scaled(amount)
    return {
        "delivery_price": f"{delivery:.2f}",
        "pickup_price": f"{delivery * Decimal('0.8'):.2f}",
        "weight": values.get("weight", f"{total} {unit}" if show_weight else None),
        "weight_detail": json.dumps(
            [f"{label}: {quantity} {unit}" for label, quantity in components], ensure_ascii=False
        ),
        "variant_description": values.get("variant_description", variant),
    }


def build_tables(recipes, profile, rng, corrections):
    four = weighted_select(recipes, 65, profile, 4, rng)
    two = weighted_select(recipes, 62, profile, 2, rng, excluded=four)
    dishes, items, provenance, features = ([], [], [], [])
    portions = []
    for recipe in recipes:
        did, category = (recipe["id"], recipe["category_id"])
        rng.choice(range(1 if category == 9 else 3))
        dishes.append(
            dict(
                id=did,
                name=recipe["name"],
                description=None,
                category_id=category,
            )
        )
        provenance.append(
            {
                "dish_id": did,
                "source_dataset": recipe["source_dataset"],
                "dataset_url": URLS.get(recipe["source_dataset"]),
                "source_record": recipe["source_record"],
                "source_key": recipe["source_key"],
                "transformation": "component_assembly"
                if category in (2, 8)
                else "ingredient_addition_and_recipe_adaptation",
                "added_ingredient": recipe["added_ingredient"],
                "component_dish_ids": json.dumps(recipe["component_dish_ids"]),
                "method_basis": recipe["method_basis"],
            }
        )
        low, mode, high, min_w, max_w = RANGES[category]
        price = Decimal(str(int(round(rng.triangular(low, high, mode) / 10)) * 10))
        mass = int(round(rng.randint(min_w, max_w) / 5)) * 5
        if category == 9:
            mass = rng.choice([400, 500, 750, 1000])
        count = 4 if did in four else 2 if did in two else 1
        for variant_index in range(count):
            ingredients = list(recipe["ingredients"])
            amount, current_price, variant_name = (mass, price, None)
            unit = "мл" if category == 9 else "г."
            parts = []
            if count == 4:
                options = [
                    ("Булгур с зеленью", "булгур", 120),
                    ("Картофель из печи", "запечённый картофель", 130),
                    ("Овощи на пару", "овощи на пару", 110),
                    ("Подача без гарнира", None, 0),
                ]
                variant_name, garnish, garnish_mass = options[variant_index]
                parts = [("Основное блюдо", mass), ("Салат", 60), ("Соус", 30)]
                ingredients.extend(["листовой салат", "огурец", "томат", "оливковое масло"])
                if garnish:
                    parts.append(("Гарнир", garnish_mass))
                    ingredients.append(garnish)
                amount += 90 + garnish_mass
            elif count == 2:
                factor = Decimal("1.0") if variant_index == 0 else Decimal("1.5")
                amount = int(round(float(Decimal(mass) * factor) / 5)) * 5
                current_price = (price * factor).quantize(Decimal("0.01"))
                variant_name = "Обычная порция" if variant_index == 0 else "Увеличенная порция"
            if not parts:
                parts = [("Напиток" if category == 9 else "Основное блюдо", amount)]
            mid = len(items) + 1
            portions.append((current_price, amount, parts, unit, variant_name))
            items.append(
                dict(
                    id=mid,
                    dish_id=did,
                    variant=count > 1,
                )
            )
            features.append(
                {
                    "menu_item_id": mid,
                    "dish_id": did,
                    "ingredients_json": json.dumps(
                        list(dict.fromkeys(ingredients)), ensure_ascii=False
                    ),
                    "cooking_method": recipe["method"],
                    "cuisine": recipe["cuisine"],
                    "category_id": category,
                    "is_composite": category in (2, 8),
                    "source_group": recipe["source_key"],
                    "component_dish_ids": json.dumps(recipe["component_dish_ids"]),
                }
            )
    missing = rng.sample(
        range(N_ITEMS), round(N_ITEMS * profile["missing_weight"] / profile["counts"]["menu_items"])
    )
    category_by_dish = {row["id"]: row["category_id"] for row in dishes}
    empty_details = {
        index for index, row in enumerate(items) if category_by_dish[row["dish_id"]] in (6, 9)
    }
    joint_target = round(
        N_ITEMS * profile["missing_weight_and_detail"] / profile["counts"]["menu_items"]
    )
    joint_count = len(empty_details.intersection(missing))
    assert joint_count <= joint_target
    empty_details.update(
        rng.sample(sorted(set(missing) - empty_details), joint_target - joint_count)
    )
    empty_target = round(N_ITEMS * profile["empty_weight_detail"] / profile["counts"]["menu_items"])
    candidates = []
    for index, row in enumerate(items):
        if index in empty_details or index in missing:
            continue
        stats = profile["by_category"][str(category_by_dish[row["dish_id"]])]
        chance = stats["empty_weight_detail"] / stats["menu_item_count"]
        if chance:
            candidates.append((rng.random() ** (1 / chance), index))
    needed = empty_target - len(empty_details)
    assert 0 <= needed <= len(candidates)
    empty_details.update((index for _, index in sorted(candidates, reverse=True)[:needed]))
    settings = corrections["portions"]
    missing = set(missing).difference(mid - 1 for mid in settings["known_totals"])
    empty_details.difference_update(mid - 1 for mid in settings["known_components"])
    scales = {
        int(category): (Decimal(price), Decimal(weight))
        for category, (price, weight) in settings["category_scales"].items()
    }
    for index, (item, portion) in enumerate(zip(items, portions, strict=True)):
        did = item["dish_id"]
        category = corrections["patches"].get(str(did), {}).get("category_id", category_by_dish[did])
        item.update(
            portion_fields(
                *portion,
                scale=scales[category],
                show_weight=index not in missing,
                show_parts=index not in empty_details,
                values=settings["values"].get(str(item["id"]), {}),
            )
        )
    categories = [{"id": key, "name": value} for key, value in CATEGORIES.items()]
    return (
        {"categories": categories, "dishes": dishes, "menu_items": items},
        provenance,
        features,
    )
