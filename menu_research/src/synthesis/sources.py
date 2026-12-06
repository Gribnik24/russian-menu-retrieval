"""Read the source menu and select recipe candidates"""

from __future__ import annotations

import ast
import csv
import json
import re
from collections import Counter, defaultdict

from .common import ingredient_key, norm
from .constants import (
    ALCOHOL,
    ANIMAL,
    BAD_TITLE,
    EGG,
    FILES,
    PASTRY,
    REGEX,
    SEASONING,
)


def read_original(*, paths):
    tables = {}
    for name, delimiter in [("categories", ","), ("dishes", ";")]:
        with (paths.original / f"{name}.csv").open(encoding="cp1251", newline="") as f:
            tables[name] = list(csv.DictReader(f, delimiter=delimiter))
    pattern = re.compile(
        "^(\\d+),(\\d+),([^,]*),([^,]*),([^,]*),(.*?),(\\[.*\\]|NULL),(True|False),(.+)$"
    )
    rows = []
    lines = (paths.original / "menu_items.csv").read_text(encoding="cp1251").splitlines()
    original_fields = next(csv.reader(lines[:1]))
    for line in lines[1:]:
        outer = next(csv.reader([line]))
        inner = outer[0] if len(outer) == 1 else line
        match = pattern.fullmatch(inner)
        if not match:
            raise ValueError(f"Не удалось однозначно прочитать исходную позицию: {line[:80]}")
        row = dict(zip(original_fields, match.groups(), strict=True))
        rows.append(row)
    tables["menu_items"] = rows
    assert len(rows) == 178, "Изменился исходник: сначала обновите профиль и целевые параметры"
    dish_map = {int(row["id"]): row for row in tables["dishes"]}
    groups = defaultdict(list)
    for row in rows:
        assert int(row["dish_id"]) in dish_map
        groups[int(row["dish_id"])].append(row)
    dish_counts = Counter(int(dish["category_id"]) for dish in dish_map.values())
    empty_details = [row for row in rows if json.loads(row["weight_detail"]) == []]
    empty_by_category = Counter(
        int(dish_map[int(row["dish_id"])]["category_id"]) for row in empty_details
    )
    profile = {
        "counts": {"menu_items": len(rows)},
        "dish_category_counts": dict(sorted(dish_counts.items())),
        "missing_weight": sum(row["weight"] in ("", "NULL") for row in rows),
        "empty_weight_detail": len(empty_details),
        "missing_weight_and_detail": sum(
            row["weight"] == "NULL" for row in empty_details
        ),
        "by_category": {},
    }
    for cat in range(1, 14):
        portions = [
            items for did, items in groups.items() if int(dish_map[did]["category_id"]) == cat
        ]
        profile["by_category"][str(cat)] = {
            "dish_count": dish_counts[cat],
            "menu_item_count": sum(len(items) for items in portions),
            "empty_weight_detail": empty_by_category[cat],
            "group_sizes": dict(Counter(len(items) for items in portions)),
        }
    return tables, profile


def recipe_source(directory, source):
    filename = FILES[source]
    path = next(directory.rglob(filename), None)
    if path is None:
        raise FileNotFoundError(f"Missing recipe source: {filename}")
    return path


def clean_ingredients(values):
    result = []
    seen = set()
    for value in values:
        value = re.sub("\\([^)]*\\)", "", str(value)).strip().lower()
        value = re.sub("\\s+", " ", value).strip(' .,;"«»')
        if not value or re.search("[a-zA-Z]", value):
            continue
        key = ingredient_key(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    principal = [value for value in result if not SEASONING.search(value)]
    secondary = [value for value in result if SEASONING.search(value)]
    return principal + secondary


def menu_ingredients(values, title):
    """Сначала сохраняем продукты, названные в заголовке, и мясо/рыбу, затем прочие"""
    roots = {word[:3] for word in norm(title).split() if len(word) >= 3}
    ranked = []
    for index, value in enumerate(values):
        in_title = any((word[:3] in roots for word in norm(value).split() if len(word) >= 3))
        flesh = bool(ANIMAL.search(value) and (not EGG.search(value)))
        ranked.append((not in_title, not flesh, bool(SEASONING.search(value)), index, value))
    return [entry[-1] for entry in sorted(ranked)[:9]]


def category_matches(name, ingredient_text, category):
    """Отсекает совпадение названия чужой категории внутри названия рецепта"""
    if category != 6 and re.search("^(?:соус|заправка|маринад|аджика|чатни)\\b", name, re.I):
        return False
    if category in (1, 3, 4, 7, 11, 12, 13) and PASTRY.search(name):
        return False
    if category in (1, 3, 4, 7, 11, 13) and REGEX[12].search(name):
        return False
    if category in (1, 3, 4, 11, 13) and re.search("\\bсалат", name, re.I):
        return False
    if category == 1:
        if not re.search(
            "^(?:(?:[а-яё-]+(?:ый|ий|ой|ая|яя|ое|ее|ые|ие))\\s+){0,2}(?:баран|свинин|свин\\w*|куриц|курин|говяд|индей|утин|утк|рыб|лосос|с[её]мг|форел|треск|макрурус|тунец|кревет|кальмар|щупальц|голен|колбас|котлет|ребр|р[её]брыш|печень|вырезк|грудинк|стейк|зразы|скумбри|цыпл|сосиск|баклажан|тыква|овощи)",
            name,
            re.I,
        ):
            return False
    if category == 3:
        if not re.search(
            "^(?:гарнир|пюре|рис\\b|гречневая каша|гречка|булгур|кускус|картофель\\b|овощи\\b|капуста|цветная капуста)",
            name,
            re.I,
        ):
            return False
        if re.search("салат|козинак|десерт|печень|конфет|пирог|для роллов", name, re.I):
            return False
        if re.search("персик|банан|ягод|яблок|груш|вишн|абрикос", name, re.I):
            return False
        if not re.search(
            "картофел|крупа|греч|\\bрис\\b|пшено|булгур|кускус|перлов|ячнев|фасол|горох|чечевиц|капуст|морков|батат|тыкв|св[её]кл|брокколи|сельдер",
            ingredient_text,
            re.I,
        ):
            return False
        if re.search("\\bмяс|рыб|куриц|курин|говяд|свин", name, re.I):
            return False
        if re.search("каша.*молок|молочн.*каша", name, re.I):
            return False
    if category == 4:
        if re.search(
            "бутерброд|намазк|салат|паштет|\\bсуп\\b|солянк|борщ|рассольник|сладк|творож|яблок|груш|ванил",
            name,
            re.I,
        ):
            return False
    if category == 6:
        if re.search("рассольник|для борща|для супа|заправка.*для", name, re.I):
            return False
    if category == 5:
        if re.search("бутерброд|закусоч|несладк|с яйц|с зеленью", name, re.I):
            return False
        if re.search(
            "майонез|горчиц|чеснок|лук |соус соевый|соевый соус|кетчуп|бульон",
            ingredient_text,
            re.I,
        ):
            return False
    if category == 7 and re.search(
        "сладк|апельсинов.*гренк|шоколад|какао|сахарн|десерт|варень", name, re.I
    ):
        return False
    if category == 9:
        if re.search(
            "крем|желе|мусс|торт|пирог|печень|котлет|каша|суп|морожен|запеканк|куриц", name, re.I
        ):
            return False
    if category == 10 and re.search("заправка", name, re.I):
        return False
    if category == 12:
        if re.search("колбас|запеканк|салат|котлет|пирог|соус|паста|рогалик|закуск", name, re.I):
            return False
        if re.search("сладк|сухофрукт|ванильн|фруктов|молочн", name, re.I):
            return False
        if not re.search(
            "\\b(?:суп\\b|борщ\\w*|солянк\\w*|рассольник\\w*|уха\\b|харчо\\b|гаспачо\\b|окрошк\\w*)",
            name,
            re.I,
        ):
            if not re.search("^(?:бульон|куриный бульон|мясной бульон|рыбный бульон)", name, re.I):
                return False
    if category == 11:
        if re.search("тартар", name, re.I):
            return False
        if not re.search(
            "^(?:(?:[а-яё-]+(?:ый|ий|ой|ая|яя|ое|ее|ые|ие|ьи))\\s+){0,2}(?:стейк\\w*\\b|рибай\\b|стриплойн\\b)",
            name,
            re.I,
        ):
            return False
    if category == 13:
        if re.search("маринад.*для|салат|соус|\\bсуп\\b|солянк|тесто|сосиск", name, re.I):
            return False
    return True


def recipe_candidates(*, paths):
    pools = defaultdict(list)
    path = recipe_source(paths.sources, "povarenok")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            try:
                parsed = ast.literal_eval(row["ingredients"])
                if not isinstance(parsed, dict):
                    raise ValueError("not dict")
            except (ValueError, SyntaxError):
                continue
            name = re.sub('["«»\u201e\u201c\u201d]', "", row["name"])
            name = re.sub("\\s+", " ", name).strip(" .")
            if not 7 <= len(name) <= 80 or re.search("[a-zA-Z\\d]", name) or BAD_TITLE.search(name):
                continue
            ingredients = clean_ingredients(parsed)
            if not 3 <= len(ingredients) <= 35:
                continue
            text = " ".join(ingredients)
            meat = any((ANIMAL.search(value) and (not EGG.search(value)) for value in ingredients))
            candidate = {
                "name": name,
                "ingredients": ingredients,
                "source_dataset": "povarenok",
                "source_record": index,
                "source_key": row["url"],
                "cuisine": "Домашняя и ресторанная",
            }
            for category, pattern in REGEX.items():
                if not pattern.search(name):
                    continue
                if category in (1, 11, 13) and (not meat):
                    continue
                if category == 3 and meat:
                    continue
                if not category_matches(name, text, category):
                    continue
                if category == 9 and (meat or ALCOHOL.search(name + " " + text)):
                    continue
                if category == 5 and meat:
                    continue
                if category == 5 and (
                    not re.search(
                        "сахар|сироп|м[её]д\\b|шоколад|какао|ягод|вишн|малин|клубник|абрикос|банан|апельсин|груш|яблок|финик|изюм|сухофрукт",
                        text,
                        re.I,
                    )
                ):
                    continue
                if category == 4 and re.search("сладк|творож|манн|яблоч|десерт|молочн", name, re.I):
                    continue
                pools[category].append(candidate)
    return pools
