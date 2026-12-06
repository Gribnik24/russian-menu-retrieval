"""Recipe selection, fixed corrections and preserved description texts"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import re
from collections import Counter

from .common import ingredient_key, norm
from .constants import CORPUS_REVISION, DRINK, FINAL_NAMES, N_DISHES, SAVORY, SWEET
from .sources import menu_ingredients, recipe_candidates, recipe_source
from .tables import component_label


def allocate(weights, total):
    denominator = sum(weights.values())
    quotas = {key: int(value * total / denominator) for key, value in weights.items()}
    order = sorted(
        weights, key=lambda key: (-(weights[key] * total / denominator - quotas[key]), key)
    )
    for key in order[: total - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def inferred_method(name, category):
    if re.search("окрошк|гаспачо|холодн.*суп", name, re.I):
        return "холодная подача"
    if re.search("запеч|духов", name, re.I):
        return "запекание"
    if re.search("на сковород|в сковород", name, re.I):
        return "обжаривание"
    if category in (1, 11, 13):
        return "гриль"
    if category == 9:
        return (
            "горячая подача"
            if re.search("\\bчай\\b|какао", name, re.I)
            and (not re.search("холод|айс|ледян", name, re.I))
            else "холодная подача"
        )
    if category in (6, 10):
        return "холодная подача"
    if re.search("паровы|на пару", name, re.I):
        return "приготовление на пару"
    if re.search("запеч|духов|гратен|пирог|кекс|запеканк", name, re.I):
        return "запекание"
    if re.search("туш|рагу|жаркое|гуляш", name, re.I):
        return "тушение"
    if category == 12 or re.search("плов|пельмен|вареник|пюре", name, re.I):
        return "варка"
    if re.search("котлет|олад|сырник|блин|жарен|наггет|крокет|гренк", name, re.I):
        return "обжаривание"
    return "порционная подача"


def modify_recipe(candidate, category, rng, banned_names, used_names):
    recipe = dict(candidate)
    base = menu_title(recipe["name"])
    if category == 5 or (
        category == 6
        and re.search(
            "слад|ягод|ванил|шокол|карамел|фрукт|малин|смородин|вишн|клубнич|для блинов", base, re.I
        )
    ):
        options = list(SWEET)
    else:
        options = list(DRINK if category == 9 else SAVORY)
    rng.shuffle(options)
    existing = " ".join((norm(x) for x in recipe["ingredients"]))
    for addition, instrumental in options:
        noun = norm(addition).split()[-1][:5]
        if noun in existing:
            continue
        tail = base.rsplit(" с ", 1)[-1]
        conjunction = (
            " и " if " с " in base and (not re.search("\\b(?:на|в|под|из)\\b", tail)) else " с "
        )
        name = base + conjunction + instrumental
        if len(name) > 120 or norm(name) in banned_names or norm(name) in used_names:
            continue
        recipe.update(
            name=name,
            category_id=category,
            ingredients=menu_ingredients(recipe["ingredients"], base) + [addition],
            added_ingredient=addition,
            method=recipe.get("method", inferred_method(base, category)),
            method_basis="manual_adaptation"
            if recipe["source_dataset"] != "povarenok"
            else "title_rule_or_serving_assumption",
            component_dish_ids=[],
        )
        return recipe
    return None


def menu_title(value):
    """Убирает авторские посвящения и бытовые примечания из названия меню"""
    value = re.sub("\\s*\\([^)]*\\)", "", value)
    value = value.split(":", 1)[0]
    value = re.sub("\\s+(?:от|для)\\s+.+$", "", value, flags=re.I)
    value = re.sub("\\s+по .+?рецепту.*$", "", value, flags=re.I)
    value = re.sub("\\s+", " ", value).strip(" .,;-")
    if value.isupper():
        value = value.capitalize()
    return value


def apply_final_names(dishes):
    """Разовая принятая редактура после синтеза: не меняет RNG, ID и рецептуры"""
    by_id = {dish["id"]: dish for dish in dishes}
    for did, names in FINAL_NAMES.items():
        if did not in by_id or by_id[did]["name"] not in names:
            raise ValueError(f"Неожиданное блюдо {did} для финальной редакции названий")
    for did, (_, name) in FINAL_NAMES.items():
        by_id[did]["name"] = name


def facts_fingerprint(tables, features):
    """Identify the dishes and ingredients for which the saved descriptions were written"""
    facts = {
        "catalog": [[d["id"], d["name"], d["category_id"]] for d in tables["dishes"]],
        "features": [
            [
                int(row["menu_item_id"]),
                int(row["dish_id"]),
                json.loads(row["ingredients_json"]),
                row["cooking_method"],
                json.loads(row["component_dish_ids"]),
            ]
            for row in features
        ],
    }
    raw = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def apply_corpus_corrections(tables, features, provenance, recipes, corrections):
    """Финальная редактура после RNG; наборы собираются из исправленных основ.

    Работаем с копиями: ошибочная предпосылка не должна применить часть пакета.
    Общий ингредиент другого компонента и гарнир не заменяются глобальным replace
    """
    patches = {int(key): value for key, value in corrections["patches"].items()}
    planned = copy.deepcopy(tables)
    planned_features = copy.deepcopy(features)
    planned_provenance = copy.deepcopy(provenance)
    dishes = {row["id"]: row for row in planned["dishes"]}
    items = {row["id"]: row for row in planned["menu_items"]}
    recipe_by_id = {row["id"]: row for row in recipes}
    bases = {did: list(row["ingredients"]) for did, row in recipe_by_id.items()}
    for did, patch in patches.items():
        if did not in dishes or dishes[did]["name"] != patch["expected_name"]:
            raise ValueError(f"Неожиданное блюдо {did} для полной редакции корпуса")
        allowed = {
            "expected_name",
            "reason",
            "name",
            "category_id",
            "cooking_method",
            "ingredients_replace",
            "ingredients_add",
            "ingredients_remove",
        }
        if patch.keys() - allowed:
            raise ValueError(f"Неизвестные поля исправления {did}: {patch.keys() - allowed}")
        if recipe_by_id[did]["component_dish_ids"] and any(
            (
                key in patch
                for key in ("ingredients_replace", "ingredients_add", "ingredients_remove")
            )
        ):
            raise ValueError("Состав набора исправляется через его компоненты")
        replacements = patch.get("ingredients_replace", {})
        removals = set(patch.get("ingredients_remove", []))
        missing = (set(replacements) | removals) - set(bases[did])
        if missing:
            raise ValueError(f"Нет ожидаемых ингредиентов {did}: {missing}")
        values = [replacements.get(value, value) for value in bases[did] if value not in removals]
        values.extend(patch.get("ingredients_add", []))
        bases[did] = list(dict.fromkeys(values))
        for field in ("name", "category_id"):
            if field in patch:
                dishes[did][field] = patch[field]
    for did, recipe in recipe_by_id.items():
        refs = recipe["component_dish_ids"]
        if refs:
            if any((recipe_by_id[ref]["component_dish_ids"] for ref in refs)):
                raise ValueError("Вложенные наборы не поддерживаются")
            required = list(dict.fromkeys((value for ref in refs for value in bases[ref])))
            bases[did] = list(dict.fromkeys([v for v in bases[did] if v in required] + required))
    groups = Counter((row["dish_id"] for row in items.values()))
    garnishes = {
        "Булгур с зеленью": "булгур",
        "Картофель из печи": "запечённый картофель",
        "Овощи на пару": "овощи на пару",
        "Подача без гарнира": None,
    }
    for feature in planned_features:
        did = int(feature["dish_id"])
        item = items[int(feature["menu_item_id"])]
        values = list(bases[did])
        if groups[did] == 4:
            if item["variant_description"] not in garnishes:
                raise ValueError(f"Неизвестный гарнир {item['id']}")
            values.extend(["листовой салат", "огурец", "томат", "оливковое масло"])
            garnish = garnishes[item["variant_description"]]
            if garnish:
                values.append(garnish)
        unique = {}
        for value in values:
            unique.setdefault(tuple(sorted(norm(value).split())), value)
        feature["ingredients_json"] = json.dumps(list(unique.values()), ensure_ascii=False)
        if "category_id" in patches.get(did, {}):
            feature["category_id"] = dishes[did]["category_id"]
        if "cooking_method" in patches.get(did, {}):
            feature["cooking_method"] = patches[did]["cooking_method"]
    for row in planned_provenance:
        if "cooking_method" in patches.get(int(row["dish_id"]), {}):
            row["method_basis"] = "audited_synthetic_title_or_serving_assumption"
    tables.clear()
    tables.update(planned)
    features[:] = planned_features
    provenance[:] = planned_provenance
    return {
        "id": corrections["revision"],
        "date": corrections["date"],
        "decision": "Full semantic consistency review; fixed synthetic editorial corrections",
        "directly_patched_dishes": sorted(patches),
        "full_semantic_review_completed": True,
        "independent_human_expert_review": False,
        "previous_revision": CORPUS_REVISION,
    }


def apply_authored_descriptions(tables, features, *, paths):
    """Подставляет зафиксированные тексты только к согласованному снимку составов"""
    path = paths.output / "authored_descriptions.json"

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Повтор ключа {key} в {path.name}")
            result[key] = value
        return result

    authored = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    fingerprint = facts_fingerprint(tables, features)
    if fingerprint != authored["facts_fingerprint"]:
        raise ValueError("Изменились блюда или составы: сначала согласуйте карточки и описания")
    texts = authored.get("descriptions")
    if not isinstance(texts, dict):
        raise ValueError("Описания должны быть словарём по идентификатору блюда")
    required = {str(d["id"]) for d in tables["dishes"]}
    if texts.keys() != required:
        raise ValueError(
            f"Не совпадает набор описаний: пропущены {required - texts.keys()}, лишние {texts.keys() - required}"
        )
    for key, value in texts.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Некорректное описание блюда {key}")
    nonempty = [value for value in texts.values() if value is not None]
    if len(set(nonempty)) != len(nonempty):
        raise ValueError("Есть полностью одинаковые описания")
    for dish in tables["dishes"]:
        dish["description"] = texts[str(dish["id"])]
    return {
        "method": "saved_model_generated_descriptions_with_editorial_review",
        "model_version": "not_recorded",
        "nonempty": len(nonempty),
    }


def choose_recipes(profile, tables, rng, *, paths):
    banned = {norm(row["name"]) for row in tables["dishes"]}
    quotas = allocate({int(k): v for k, v in profile["dish_category_counts"].items()}, N_DISHES)
    used_names, used_sources, used_compositions, used_bases = (set(), set(), set(), set())
    recipes = []
    world = json.loads((paths.output / "world_templates.json").read_text(encoding="utf-8"))
    for source, templates in world.items():
        with recipe_source(paths.sources, source).open(encoding="utf-8-sig", newline="") as stream:
            field = "name" if source == "indian" else "Dish Name"
            source_rows = {}
            for index, row in enumerate(csv.DictReader(stream), 1):
                source_rows.setdefault(row[field], (index, row))
        for template in templates:
            index, row = source_rows[template["source_name"]]
            candidate = dict(
                template,
                source_dataset=source,
                source_record=index,
                source_key=f"{source}:{template['source_name']}",
            )
            recipe = modify_recipe(candidate, template["category"], rng, banned, used_names)
            if recipe is None:
                raise ValueError(template["source_name"])
            recipe["source_ingredients"] = row[
                "ingredients" if source == "indian" else "Ingredients"
            ]
            recipes.append(recipe)
            used_names.add(norm(recipe["name"]))
            used_sources.add(recipe["source_key"])
            used_compositions.add(tuple(sorted((ingredient_key(x) for x in recipe["ingredients"]))))
            used_bases.add(tuple(sorted((ingredient_key(x) for x in candidate["ingredients"]))))
    pools = recipe_candidates(paths=paths)
    for category, quota in sorted(quotas.items()):
        if category in (2, 8):
            continue
        candidates = list(pools[category])
        rng.shuffle(candidates)
        target = quota - sum((row["category_id"] == category for row in recipes))
        count = 0
        for candidate in candidates:
            if count == target:
                break
            if candidate["source_key"] in used_sources:
                continue
            base_signature = tuple(sorted((ingredient_key(x) for x in candidate["ingredients"])))
            if base_signature in used_bases:
                continue
            recipe = modify_recipe(candidate, category, rng, banned, used_names)
            if recipe is None:
                continue
            signature = tuple(sorted((ingredient_key(x) for x in recipe["ingredients"])))
            if signature in used_compositions:
                continue
            used_names.add(norm(recipe["name"]))
            used_sources.add(recipe["source_key"])
            used_compositions.add(signature)
            used_bases.add(base_signature)
            recipes.append(recipe)
            count += 1
        if count != target:
            raise ValueError(f"Недостаточно основ для категории {category}: {count}/{target}")
    recipes.sort(key=lambda row: (row["category_id"], norm(row["name"])))
    for index, recipe in enumerate(recipes, 1):
        recipe["id"] = index
    parts = [row for row in recipes if row["category_id"] in (1, 4, 11, 13)]
    seen_sets = set()
    attempts = 0
    while sum((row["category_id"] in (2, 8) for row in recipes)) < quotas[2] + quotas[8]:
        attempts += 1
        if attempts > 20000:
            raise ValueError("Не удалось составить достаточно разных наборов")
        category = 2 if sum((row["category_id"] == 2 for row in recipes)) < quotas[2] else 8
        selected = rng.sample(parts, 2 if category == 2 else 3)
        key = tuple(sorted((row["id"] for row in selected)))
        if key in seen_sets:
            continue
        seen_sets.add(key)
        names = [component_label(row) for row in selected]
        if len(set(names)) != len(names):
            continue
        name = ("Дуэт: " if category == 2 else "Большой набор: ") + " + ".join(names)
        if len(name) > 120 or norm(name) in used_names or norm(name) in banned:
            continue
        used_names.add(norm(name))
        ingredients = list(
            dict.fromkeys((value for row in selected for value in row["ingredients"]))
        )
        recipes.append(
            {
                "id": len(recipes) + 1,
                "name": name,
                "category_id": category,
                "ingredients": ingredients,
                "method": "порционная подача",
                "cuisine": "Составное меню",
                "source_dataset": "composed",
                "source_record": None,
                "source_key": "composed:" + ":".join(map(str, key)),
                "added_ingredient": None,
                "method_basis": "synthetic_set",
                "component_dish_ids": list(key),
            }
        )
    assert len(recipes) == N_DISHES
    return recipes
