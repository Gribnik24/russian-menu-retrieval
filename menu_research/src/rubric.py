"""Revision of the frozen textual rubric: noun boundaries and explicit component bases.

The complete rule snapshot is retained here so historical manifests and their
evaluation stay reproducible. Corrections apply to every pair, not selected IDs
"""

import re

from . import schema as corpus

TERMS = {
    "apple": "яблоко",
    "apricot": "абрикос или курага",
    "avocado": "авокадо",
    "banana": "банан",
    "beans": "фасоль",
    "beef": "говядина или телятина",
    "beef_liver": "говяжья печень",
    "beet": "свёкла",
    "broccoli": "брокколи",
    "buckwheat": "гречка",
    "cauliflower": "цветная капуста",
    "cheese": "сыр",
    "cherry": "вишня",
    "chicken": "курица",
    "chocolate": "шоколад или какао",
    "cocoa": "какао",
    "cod": "треска",
    "cream": "сливки или сметана",
    "cucumber": "огурец",
    "daikon": "дайкон",
    "dairy": "молочные продукты",
    "duck": "утка",
    "egg": "яйца",
    "fish": "рыба",
    "garlic": "чеснок",
    "ginger": "имбирь",
    "honey": "мёд",
    "kvass": "квас",
    "lamb": "баранина",
    "lentil": "чечевица",
    "mandarin": "мандарин",
    "mayonnaise": "майонез",
    "meat": "мясо или птица",
    "mint": "мята",
    "mushrooms": "грибы",
    "nuts": "орехи",
    "onion": "лук, включая зелёный",
    "pea": "горох",
    "pear": "груша",
    "pork": "свинина",
    "potato": "картофель",
    "pumpkin": "тыква",
    "rice": "рис",
    "rice_noodles": "рисовая лапша",
    "seafood": "морепродукты",
    "shrimp": "креветки",
    "soy": "соевый соус",
    "squid": "кальмар",
    "tofu": "тофу",
    "turkey": "индейка",
    "vegetable_base": "овощная основа",
}


def stems(words):
    return r"\b(?:" + "|".join(word + r"\w*" for word in words.split()) + ")"


CHEESE = (
    r"\bсыр(?:а|е|у|ы|ом|ов|ами|н\w*|к\w*)?\b|\bпанир(?:а|е|ом)?\b|\bфет(?:а|ы|е|у|ой)\b|"
    + stems("брынз пармезан моцарел рикот маскарпон сулугун")
)
FISH = (
    stems(
        "рыб семг лосос форел треск горбуш щук судак скумбр сельд селед сибас палтус тунец тунц пангасиус минта окун карп сайр сардин анчоус дорад тилапи камбал нерка шпрот"
    )
    + r"|\bсом(?:а|ом|е|ы)?\b|морск\w+ черт\w*|(?:красн\w+|рыбн\w+)\s+икр\w*"
)
SEAFOOD = (
    stems("кревет кальмар осьминог миди гребеш морепродукт")
    + r"|крабов\w+ мяс\w*|\bкраб(?:а|ом|ов)?\b"
)
NUTS = r"\bорех(?:а|и|ов|ами|ом|у)?\b|" + stems("миндал кешью фундук фисташ арахис")
PORK = stems("свин")
BEEF = stems("говя телят")
CHICKEN = stems("куриц курин цыплен цыпля")
TURKEY = stems("индей индюш")
LAMB = stems("баран")
DUCK = r"\bут(?:ка|ки|ке|кой|ку|ин\w*|оч\w*)\b"
SPECIES = "|".join((PORK, BEEF, CHICKEN, TURKEY, LAMB, DUCK))
MINCE = r"\bфарш(?:а|у|ем|е|и|ей|ам|ами|ах|ев\w*)?\b"
MEAT = (
    SPECIES
    + r"|\bмяс(?:о|а|ом|е|н\w+)\b|"
    + MINCE
    + "|"
    + stems("сосиск колбас ветчин буженин бекон карбонад")
)
MEAT_HOMONYMS = (
    r"\bколбасн\w+\s+сыр\w*|\b(?:рыбн|овощн|растительн)\w+\s+фарш\w*"
    r"|\bфарш\w*\s+из\s+(?:рыб|овощ)\w*"
)
QUALIFIED_MEAT = (
    r"\b(?:курин|индюш|говяж|свин|теляч|барань|утин)\w+\s+(?:фарш|тефтел|колбас|сосиск)\w*"
)
MEAT_SPECIES = {"beef", "pork", "duck", "lamb", "chicken", "turkey"}
FRUIT = stems(
    "яблок яблоч груш банан персик абрикос апельсин мандарин киви ананас дын арбуз хурм лимон лайм сливов плод фрукт"
)
BERRIES = stems("ягод черник клюкв брусник вишн малин клубник смородин ежевик голубик")
CITRUS = stems("лимон апельсин мандарин лайм грейпфрут помело цитрус")
ACID = stems("кислин кисловат кисло кислинк кисле") + r"|\bкисл(?:ый|ая|ое|ые|ым|ую|ого)\b"
HERBS = stems("укроп петрушк кинз базилик мелисс розмарин тимьян мят тархун руккол зелень")
CREAM = stems("сливки сливок сливкам сметан") + r"|\bсливочн\w+\s+(?:основ|соус|суп|вкус|крем)\w*"

PATTERNS = {
    "apple": stems("яблок яблоч"),
    "apricot": stems("абрикос кураг"),
    "avocado": stems("авокадо"),
    "banana": stems("банан"),
    "beans": stems("фасол"),
    "beef": BEEF,
    "beef_liver": r"говяж\w+\s+печен\w*|печен\w+\s+говяж\w+",
    "beet": stems("свекл свекол"),
    "broccoli": stems("брокколи"),
    "buckwheat": stems("гречк гречнев"),
    "cauliflower": r"цветн\w+\s+капуст\w*",
    "cheese": CHEESE,
    "cherry": stems("вишн"),
    "chicken": CHICKEN,
    "chocolate": stems("шоколад какао"),
    "cocoa": stems("какао"),
    "cod": stems("треск"),
    "cream": r"\bслив(?:ки|ок|ками|ках|кам)\b|" + stems("сметан"),
    "cucumber": stems("огур"),
    "daikon": stems("дайкон"),
    "dairy": CHEESE
    + "|"
    + stems(
        "молок молоч сливки сливок сливкам сметан айран йогурт кефир ряженк катык сыворотк творог творож морожен сгущен"
    )
    + r"|(?:сливочн\w+|топлен\w+)\s+масл\w*",
    "duck": DUCK,
    "egg": stems("яйц яич желтк желточ") + r"|\bперепелин\w+ яйц\w*",
    "fish": FISH,
    "garlic": stems("чеснок чесноч"),
    "ginger": stems("имбир"),
    "honey": r"\bмед(?:а|ом|е|у|ов\w*)?\b",
    "kvass": stems("квас"),
    "lamb": LAMB,
    "lentil": stems("чечевиц чечевич"),
    "mandarin": stems("мандарин"),
    "mayonnaise": stems("майонез"),
    "meat": MEAT,
    "mint": r"\bмят(?:а|ы|ой|у|е|н\w*)\b",
    "mushrooms": stems("гриб шампинь опят опен грузд вешен лисичк маслят подберез"),
    "nuts": NUTS,
    "onion": r"\bлук(?:а|е|у|ом|и|ов\w*)?\b|" + stems("поре шалот"),
    "pea": stems("горох горош"),
    "pear": stems("груш"),
    "pork": PORK,
    "potato": stems("картоф"),
    "pumpkin": stems("тыкв"),
    "rice": r"\bрис(?:а|е|ом|у|ов\w*)?\b|\bбасмати\b",
    "rice_noodles": r"рисов\w+\s+лапш\w*",
    "seafood": SEAFOOD,
    "shrimp": stems("кревет"),
    "soy": r"соев\w+\s+соус\w*",
    "squid": stems("кальмар"),
    "tofu": stems("тофу"),
    "turkey": TURKEY,
    "vegetable_base": stems("картоф капуст морков свекл свекол кабач тыкв баклажан"),
}
GENERIC_MEAT = (
    MINCE
    + "|"
    + stems("колбас сосиск ветчин бекон грудинк карбонад буженин тефтел")
    + r"|\bмясн\w+\s+(?:филе|начинк|котлет|фрикадел)\w*"
)
UNCERTAIN = {
    "apricot": stems("сухофрукт"),
    "beef": GENERIC_MEAT,
    "beef_liver": stems("печен паштет"),
    "broccoli": r"овощн\w+\s+ассорти",
    "cauliflower": r"овощн\w+\s+ассорти",
    "cherry": r"ягодн\w+\s+(?:сироп|пюре|джем)\w*",
    "chicken": GENERIC_MEAT,
    "cocoa": stems("шоколад"),
    "cream": r"\bсливочн\w+\s+(?:соус|основ|суп|крем)\w*",
    "dairy": stems("морожен маргарин конфет") + r"|молочн\w+\s+основ\w*",
    "duck": GENERIC_MEAT,
    "egg": stems("майонез бисквит тарталет тесто тесте паниров кляр"),
    "fish": r"крабов\w+\s+палоч\w*",
    "garlic": stems("аджик чатни айоли") + r"|смес\w+\s+спец\w*",
    "ginger": r"смес\w+\s+спец\w*",
    "lamb": GENERIC_MEAT,
    "mayonnaise": r"(?:салатн\w+|кремов\w+)\s+заправк\w*",
    "meat": stems("паштет желатин кости"),
    "nuts": stems("песто чатни конфет") + r"|миндальн\w+\s+нот\w*|кондитерск\w+\s+посыпк\w*",
    "onion": r"смес\w+\s+спец\w*",
    "pork": GENERIC_MEAT,
    "rice_noodles": r"\bлапш\w*\b",
    "seafood": r"крабов\w+\s+палоч\w*",
    "soy": r"соево-\w+(?:\s+маринад\w*)?|соев\w+\s+маринад\w*",
    "turkey": GENERIC_MEAT,
}


def normalize(text):
    return text.casefold().replace("ё", "е").replace("\u2013", "-").replace("\u2014", "-")


def has(text, pattern):
    return re.search(pattern, text) is not None


def evidence(facts):
    return normalize(
        ". ".join(
            p for p in (facts["name"], facts["description"], facts["variant_description"]) if p
        )
    )


def ingredient_presence(text, term):
    if term == "dairy":
        text = re.sub(r"(?:миндальн|кокосов|соев|овсян|рисов|растительн)\w*\s+молок\w*", "", text)
    if term == "nuts":
        text = re.sub(r"мускатн\w+\s+орех\w*", "", text)
    if term == "fish":
        text = re.sub(r"рыбн\w+\s+соус\w*", "", text)
    if term == "meat":
        text = re.sub(MEAT_HOMONYMS, "", text)
    return any(
        not has(text[max(0, match.start() - 20) : match.start()], r"\bбез(?:\s+добавления)?\s*$")
        for match in re.finditer(PATTERNS[term], text)
    )


def remove_explicit_components(facts, text, term):
    """Ignore an opaque component name only when its base is explicitly stated.

    A single occurrence per field allows the name and description to refer to
    the same dish. Multiple occurrences remain ambiguous. Extra opaque items
    such as ham, bacon or unqualified liver are never removed with the component.
    The convention concerns described ingredients, not verified real recipes
    """
    fields = [
        normalize(value)
        for key in ("name", "description", "variant_description")
        if (value := facts.get(key))
    ]
    # A named base can disambiguate the specific beef-liver requirement; it
    # cannot establish a meat-free recipe from a partially matched lexicon.
    components = (
        (r"\bпаштет\w*",)
        if term == "beef_liver"
        else (
            (r"\bколбас\w*", r"\bсосиск\w*", r"\bтефтел\w*", MINCE) if term in MEAT_SPECIES else ()
        )
    )
    for component in components:
        if any(len(re.findall(component, field)) > 1 for field in fields):
            continue
        explicit = False
        for field in fields:
            match = re.search(r"(?:" + component + r")\s+из\s+([^.;]+)", field)
            if not match:
                continue
            base = re.split(r"\s+с\s+", match.group(1), maxsplit=1)[0]
            # Do not infer a base from a vague mixture or an unrelated garnish.
            if has(base, r"\b(?:смес|субпродукт|мясн)\w*"):
                continue
            known = any(
                ingredient_presence(base, ingredient)
                for ingredient in PATTERNS
                if ingredient not in ("meat", "beef_liver")
            )
            if component != r"\bпаштет\w*":
                known = any(ingredient_presence(base, ingredient) for ingredient in MEAT_SPECIES)
            explicit |= known
        if explicit:
            text = re.sub(component, "", text)
    return text


def ingredient_condition(facts, text, condition):
    term, op = condition["value"], condition["op"]
    label = TERMS[term]
    if ingredient_presence(text, term):
        return op == "has", ""
    if op == "not_has" and has(text, r"\bбез\s+(?:" + PATTERNS[term] + ")"):
        return True, ""
    if not facts["description"]:
        return None, f"По названию нельзя проверить условие «{label}». Описание отсутствует."
    opaque = UNCERTAIN.get(term)
    inspected = (
        re.sub(MEAT_HOMONYMS + "|" + QUALIFIED_MEAT, "", text) if term in MEAT_SPECIES else text
    )
    inspected = remove_explicit_components(facts, inspected, term)
    component = re.search(opaque, inspected) if opaque else None
    if component:
        if term != "beef_liver" or not has(text, r"(?:индюш|курин|утин|свин)\w*\s+печен\w*"):
            return (
                None,
                f"В карточке указано «{component.group()}». Условие «{label}» требует уточнения.",
            )
    # A described card is judged by its stated ingredients. Presence in the
    # actual recipe stays a separate question.
    return op == "not_has", ""


def semantic_condition(facts, text, condition, variants):
    field, value = condition["field"], condition["value"]
    name = normalize(facts["name"])
    if field == "ingredient":
        return ingredient_condition(facts, text, condition)
    if field == "name":
        return corpus.condition_state(facts, condition), ""
    if field == "dish_type" and value == "soup":
        soup = stems("суп борщ окрошк шурп солянк бульон") + r"|\bух(?:а|у|е|ой|и)\b"
        return facts["category"]["name"] == "Первые блюда" or has(name, soup), ""
    if field == "dish_base" and value == "chickpea":
        if has(name, r"\bнут(?:а|ом|ов\w*)?\b"):
            return True, ""
        if has(text, r"\bнут(?:а|ом|ов\w*)?\b"):
            return None, "Нут упомянут. Его роль как основы отдельного гарнира неясна."
        return False, ""
    if field == "side_dish" and value == "bulgur_with_or_without_herbs":
        return has(normalize(facts["variant_description"] or ""), stems("булгур")), ""
    if field == "preparation_or_serving" and value == "on_skewer":
        if has(text, stems("шампур шпажк шашл")):
            return True, ""
        if has(name, stems("люля кебаб")):
            return None, "Тип блюда указан, способ подачи на шампуре не описан."
        return False, ""
    if field == "portion" and value == [
        "explicit_regular_variant",
        "sole_position_with_no_size_label",
    ]:
        variant = facts["variant_description"]
        return variant == "Обычная порция" or (variant is None and variants == 1), ""
    raise ValueError(f"Unsupported semantic condition {condition}")


def graded(full, partial):
    return 2 if full else 1 if partial else 0


def soft_grade(code, facts, text):
    description = normalize(facts["description"] or "")
    name = normalize(facts["name"])
    citrus = has(text, CITRUS)
    acids = has(text, ACID)
    fruit = has(text, FRUIT)
    berry = has(text, BERRIES)
    gentle = has(text, stems("нежн мягк бархатист деликат"))
    rich = has(text, stems("густ наварист насыщ сыт"))
    refreshing = has(text, stems("свеж освеж прохлад"))
    herb = has(text, HERBS)
    crunch = has(text, stems("хруст хрустит"))
    creamy = has(text, CREAM)
    nuts = ingredient_presence(text, "nuts")
    vegetable = has(text, stems("огур редис морков капуст дайкон сельдер перец салатн"))
    if code == "P25":
        return graded(
            citrus and (refreshing or has(text, r"лимон\w+\s+(?:сок|цедр)|цедр\w+\s+лимон")), citrus
        )
    if code == "P26":
        return graded(has(text, stems("густ наварист")), rich or has(name, r"суп-пюре|крем-суп"))
    if code == "P51":
        distinct = sum(
            has(text, stems(word))
            for word in ("лимон", "лайм", "апельсин", "мандарин", "грейпфрут")
        )
        intense = has(text, stems("ярк выражен цитрус")) or distinct >= 2
        return graded(citrus and intense, citrus)
    if code == "P63":
        thick = has(text, stems("густ смузи пюре"))
        return graded(thick and (fruit or berry), thick or fruit or berry)
    if code == "P74":
        main = (
            facts["category"]["name"]
            not in {"Овощные и крупяные гарниры", "Холодные и горячие закуски"}
            or rich
        )
        no_visible_meat = bool(description) and not ingredient_presence(text, "meat")
        return graded(main and no_visible_meat, main or no_visible_meat)
    if code == "P80":
        return graded(crunch and (vegetable or refreshing), crunch or (refreshing and vegetable))
    if code == "P83":
        return graded(herb and refreshing, herb or citrus)
    if code == "P87":
        gentle_texture = has(
            description, r"(?:нежн|мягк|деликат)\w+\s+(?:текстур|начин|основ|мякот)\w*"
        )
        return graded(
            gentle_texture, gentle or (bool(description) and not has(text, stems("жгуч остр")))
        )
    if code == "P97":
        contrasts = sum(
            has(text, stems(term))
            for term in ("кисл", "слад", "прян", "жгуч", "дымн", "сливоч", "освеж")
        )
        described_contrast = has(text, r"контраст\w*|разн\w+\s+(?:прян\w+\s+)?вкус\w*")
        return graded(
            contrasts >= 2 or described_contrast,
            contrasts or has(name, stems("набор ассорти дуэт")),
        )
    if code == "P100":
        soft = gentle or has(text, stems("авокадо творог крем моцарел яйц"))
        return graded(crunch and vegetable and soft, crunch or (vegetable and soft))
    if code == "P105":
        cinnamon = has(text, stems("кориц"))
        return graded(cinnamon and (fruit or berry), cinnamon or fruit or berry)
    if code == "P106":
        nutty = has(text, r"орехов\w+\s+(?:вкус|аромат|нот|послевкус|оттенок)\w*")
        mild_nutty = has(
            description,
            r"(?:мягк|нежн|легк)\w+\s+орехов\w*|орехов\w+\s+\w+[^.]{0,16}(?:мягк|нежн)\w*",
        )
        return graded(mild_nutty, nuts or nutty)
    if code == "P108":
        acidic_marinade = has(
            description,
            r"(?:лимонн|лаймов|апельсиново-лаймов)\w+\s+(?:сок|маринад)\w*|маринад\w*\s+из\s+(?:лимон|лайм)\w*",
        )
        fruit_acid = ((fruit or berry) and acids) or acidic_marinade
        return graded(fruit_acid, fruit or berry or acids)
    if code == "P110":
        return graded(berry and acids, berry)
    if code == "P111":
        airy = has(text, stems("воздуш пыш суфле мусс меренг"))
        return graded(airy, gentle or has(text, r"легк\w+\s+(?:текстур|консистенц)\w*"))
    if code == "P112":
        return graded(creamy and gentle, creamy or (gentle and has(text, CHEESE)))
    raise ValueError(f"Unsupported soft intent {code}")
