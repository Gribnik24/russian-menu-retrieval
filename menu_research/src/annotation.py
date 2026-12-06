"""Grade menu cards using the rubric and equivalent reviewed examples"""

import re

from . import rubric
from .schema import condition_state

TUNING_PATTERNS = {
    "eggplant": rubric.stems("баклажан"),
    "carrot": rubric.stems("морков"),
    "cottage": rubric.stems("творог творож"),
    "orange": rubric.stems("апельсин"),
    "cranberry": rubric.stems("клюкв"),
    "blueberry": rubric.stems("черник"),
    "all_citrus_including_juice_and_zest": rubric.CITRUS,
}


def condition_states(card, scenario, variants):
    facts, sid = card["facts"], scenario["scenario_id"]
    text = rubric.evidence(facts)
    checked = []
    # Keep the relevance rubric independent of changes to the retrieval mask.
    for cond in scenario.get("relevance_filters", scenario["hard_filters"]):
        state = condition_state(facts, cond)
        checked.append({"condition": cond, "state": state, "basis": "structured_card_value"})
    for cond in scenario["semantic_hard_conditions"]:
        field, value = cond["field"], cond["value"]
        if field == "ingredient":
            if value in TUNING_PATTERNS:
                pattern = TUNING_PATTERNS[value]
                present = any(
                    not rubric.has(
                        text[max(0, m.start() - 20) : m.start()], r"\bбез(?:\s+добавления)?\s*$"
                    )
                    for m in re.finditer(pattern, text)
                )
            else:
                pattern = rubric.PATTERNS[value]
                inspected = re.sub(r"\bморожен\w*", "", text) if value == "dairy" else text
                present = rubric.ingredient_presence(inspected, value)
            explicit_absence = rubric.has(text, r"\bбез\s+(?:" + pattern + ")")
            vegetarian = rubric.has(text, r"\bвегетариан\w*") and value in rubric.MEAT_SPECIES | {
                "meat",
                "fish",
                "seafood",
            }
            if present:
                state, basis = cond["op"] == "has", "ingredient_explicitly_present"
            elif explicit_absence or vegetarian:
                state, basis = cond["op"] == "not_has", "explicit_absence_or_vegetarian_name"
            else:
                state, basis = None, "unmentioned_ingredient_is_unknown"
        elif field == "portion" and sid == "N14":
            state, basis = (
                facts["variant_description"] == "Обычная порция",
                "human_requires_explicit_regular_label",
            )
        elif field == "side_dish" and value == "bulgur_with_or_without_herbs":
            variant = facts["variant_description"]
            state = (
                rubric.has(rubric.normalize(variant), rubric.stems("булгур")) if variant else None
            )
            basis = "explicit_side_variant" if variant else "side_not_confirmed"
        elif field == "preparation_or_serving":
            state = True if rubric.has(text, rubric.stems("шампур шпажк шашл")) else None
            basis = "explicit_skewer_or_shashlik" if state else "serving_not_confirmed"
        elif field == "aroma" and value == "пряный":
            state = True if rubric.has(text, rubric.stems("прян")) else None
            basis = "explicit_spicy_aroma" if state else "aroma_not_confirmed"
        else:
            state, _ = rubric.semantic_condition(facts, text, cond, variants)
            basis = "explicit_name_or_dish_type_rule"
        checked.append({"condition": cond, "state": state, "basis": basis})
    return checked


def evidence_key(card, scenario, variants, *, checked=None):
    """Only reuse equivalent semantic evidence with identical condition outcomes.

    Prices, weights and variant labels are included through their condition
    outcomes. For ingredient tasks the variant text is also significant
    """
    if checked is None:
        checked = condition_states(card, scenario, variants)
    f = card["facts"]
    ingredients = any(c["field"] == "ingredient" for c in scenario["semantic_hard_conditions"])
    return (
        scenario["scenario_id"],
        f["name"],
        f["description"],
        f["category"]["name"],
        f["variant_description"] if ingredients else None,
        tuple(c["state"] for c in checked),
    )


def tuning_preference(code, facts, checked):
    if code not in {"P03", "P12", "P21"}:
        return None
    text = rubric.evidence(facts)

    def has(pattern):
        return rubric.has(text, pattern)

    if code == "P03":
        creamy = has(rubric.stems("сливочн"))
        gentle = has(rubric.stems("нежн мягк бархатист деликат"))
        full, partial = creamy and gentle, creamy or gentle
    elif code == "P12":
        fresh = has(rubric.stems("свеж освеж прохлад бодр"))
        acid = has(rubric.ACID)
        full, partial = fresh and acid, fresh or acid
    else:
        spicy = has(rubric.stems("прян"))
        strong = has(rubric.stems("выразит выражен ярк насыщ интенсив"))
        full, partial = spicy and strong, spicy
    if full:
        return 2, "Пожелание подтверждено описанием", "tuning_soft_explicit_features", checked, []
    if partial:
        return 1, "Частично выполнено пожелание", "tuning_soft_partial_features", checked, []
    return (
        1,
        "Обязательные условия выполнены; пожелание неизвестно",
        "approved_unknown_soft_rule",
        checked,
        [],
    )


def automatic_grade(card, scenario, variants, references, *, expanded_tuning=False):
    checked = condition_states(card, scenario, variants)
    states = [c["state"] for c in checked]
    if False in states:
        return 0, "Подтверждено нарушение обязательного условия", "condition_violation", checked, []
    key = evidence_key(card, scenario, variants, checked=checked)
    equivalent = references.get(key, [])
    grades = {r["grade"] for r in equivalent}
    if len(grades) == 1:
        return (
            next(iter(grades)),
            equivalent[0]["reason"],
            "equivalent_human_card_evidence",
            checked,
            [r["pair_id"] for r in equivalent],
        )
    if None in states:
        if True in states:
            return 1, "Частично подтверждены условия", "partial_conditions_rule", checked, []
        return 0, "Соответствие запросу не подтверждено", "no_confirmed_condition_rule", checked, []
    if expanded_tuning:
        result = tuning_preference(scenario.get("code"), card["facts"], checked)
        if result is not None:
            return result
    if not scenario["soft_preference"]:
        return 2, "Полное соответствие", "all_conditions_confirmed", checked, []
    soft = rubric.soft_grade(scenario["code"], card["facts"], rubric.evidence(card["facts"]))
    if soft == 2:
        return (
            2,
            "Пожелание подтверждено признаками карточки",
            "explicit_soft_feature_rule",
            checked,
            [],
        )
    if soft == 1:
        return 1, "Частично выполнено пожелание", "partial_soft_feature_rule", checked, []
    return (
        1,
        "Обязательные условия выполнены; пожелание неизвестно",
        "approved_unknown_soft_rule",
        checked,
        [],
    )
