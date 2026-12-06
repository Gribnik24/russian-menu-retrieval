"""Eight search fields, two serializations and pre-annotated direct filters"""

import csv
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

FIELDS = (
    "name",
    "description",
    "category",
    "variant_description",
    "weight",
    "delivery_price",
    "pickup_price",
    "weight_detail",
)


def money(value) -> str | None:
    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise ValueError("Boolean price")
        number = Decimal(str(value))
        if not number.is_finite() or number < 0 or number != number.quantize(Decimal("0.01")):
            raise ValueError(f"Price must be finite, nonnegative and exact to cents: {value}")
        return format(number, ".2f")
    except InvalidOperation as exc:
        raise ValueError(f"Invalid price: {value}") from exc


def clean_text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return " ".join(value.split())


def normalize_facts(facts: dict) -> dict:
    """Only whitespace is normalized, identically for both representations"""
    if not isinstance(facts, dict) or set(facts) != set(FIELDS):
        raise ValueError("Only the eight parsing fields are search inputs")
    category = facts["category"]
    if not isinstance(category, dict) or set(category) != {"name"}:
        raise ValueError("Category contains only the joined categories.name")
    result = {}
    for field in FIELDS:
        value = facts[field]
        if field == "category":
            value = {"name": clean_text(value["name"])}
        elif field == "weight_detail":
            if not isinstance(value, list):
                raise ValueError("weight_detail must be a parsed JSON list")
            value = [clean_text(part) for part in value]
        elif value is None:
            if field == "name":
                raise ValueError("name cannot be missing")
        elif field in ("delivery_price", "pickup_price"):
            if not isinstance(value, str) or money(value) != value:
                raise ValueError("Prices must be exact canonical decimal strings")
        else:
            value = clean_text(value)
        result[field] = value
    return result


def cards_from_tables(directory):
    directory = Path(directory)
    tables = {}
    for table in ("categories", "dishes", "menu_items"):
        with (directory / f"{table}.csv").open(encoding="utf-8-sig", newline="") as stream:
            tables[table] = [
                {k: None if v == "NULL" else v for k, v in row.items()}
                for row in csv.DictReader(stream)
            ]
    categories = {int(row["id"]): row["name"] for row in tables["categories"]}
    dishes = {int(row["id"]): row for row in tables["dishes"]}
    cards = []
    for row in tables["menu_items"]:
        dish = dishes[int(row["dish_id"])]
        facts = {
            "name": dish["name"],
            "description": dish["description"],
            "category": {"name": categories[int(dish["category_id"])]},
            "variant_description": row["variant_description"],
            "weight": row["weight"],
            "delivery_price": row["delivery_price"],
            "pickup_price": row["pickup_price"],
            "weight_detail": json.loads(row["weight_detail"]),
        }
        cards.append(
            {
                "menu_item_id": int(row["id"]),
                "dish_id": int(row["dish_id"]),
                "currency": "RUB",
                "facts": normalize_facts(facts),
            }
        )
    return sorted(cards, key=lambda row: row["menu_item_id"])


def render(facts: dict, mode: str) -> str:
    return render_fields(normalize_facts(facts), mode)


def render_fields(fields: dict, mode: str) -> str:
    """Serialize normalized fields in order, including a single encoder block"""
    if mode in ("B", "D"):
        return json.dumps(fields, ensure_ascii=False, allow_nan=False)
    if mode not in ("A", "C"):
        raise ValueError("Expected mode A, B, C or D")
    parts = []
    for field, value in fields.items():
        if field == "category":
            parts.append(value["name"])
        elif field == "weight_detail":
            parts.extend(value or ["[]"])
        else:
            parts.append("null" if value is None else value)
    return " ".join(parts)


def quantity(text: str | None) -> tuple[str, Decimal] | None:
    if text is None:
        return None
    match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(кг|г\.?|мл|л)\s*", text)
    if not match:
        return None
    number, unit = match.groups()
    dimension = "mass_g" if unit in ("кг", "г", "г.") else "volume_ml"
    return dimension, Decimal(number.replace(",", ".")) * (1000 if unit in ("кг", "л") else 1)


def validate_condition(condition: dict) -> None:
    if not isinstance(condition, dict) or set(condition) != {"field", "op", "value"}:
        raise ValueError("A condition requires exactly field, op and value")
    field, op, value = (condition[key] for key in ("field", "op", "value"))
    if field in ("name", "description", "category.name"):
        ops = ("in", "not_in") if field == "category.name" else ("contains_any",)
        valid = (
            op in ops
            and isinstance(value, list)
            and bool(value)
            and all(isinstance(part, str) and part.strip() for part in value)
        )
    elif field == "variant_description":
        valid = op == "eq" and isinstance(value, str) and bool(value.strip())
    elif field in ("delivery_price", "pickup_price"):
        valid = op in ("lte", "gte") and isinstance(value, str) and money(value) == value
    elif field == "weight":
        valid = op in ("lte", "gte") and isinstance(value, str) and quantity(value) is not None
    else:
        valid = False
    if not valid:
        raise ValueError(f"Unsupported parsing-only condition: {condition}")


def condition_state(facts: dict, condition: dict) -> bool | None:
    field, op, expected = (condition[key] for key in ("field", "op", "value"))
    if field == "category.name":
        state = facts["category"]["name"] in expected
        return state if op == "in" else not state
    value = facts[field]
    if value is None:
        return None
    if field in ("name", "description"):

        def normalize(text):
            return clean_text(text).casefold().replace("ё", "е")

        return any(normalize(term) in normalize(value) for term in expected)
    if field == "variant_description":
        return value == clean_text(expected)
    if field == "weight":
        actual, threshold = quantity(value), quantity(expected)
        if actual is None or actual[0] != threshold[0]:
            return None
        left, right = actual[1], threshold[1]
    else:
        left, right = Decimal(value), Decimal(expected)
    return left <= right if op == "lte" else left >= right
