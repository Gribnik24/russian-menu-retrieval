"""Common fact blocks for both serializations; no silent truncation"""

from .encoding import token_count
from .schema import FIELDS, normalize_facts, render_fields


def pair_blocks(card, tokenizer, spec):
    facts = normalize_facts(card["facts"])
    limit = spec["encoding"]["max_sequence_length"]

    def block(part):
        row = {"menu_item_id": card["menu_item_id"], "dish_id": card["dish_id"]}
        for mode in "ab":
            text = render_fields(part, mode.upper())
            row[f"text_{mode}"] = text
            row[f"tokens_{mode}"] = token_count(tokenizer, spec, text)
        return row

    def fits(row):
        return max(row["tokens_a"], row["tokens_b"]) <= limit

    whole = block(facts)
    if fits(whole):
        return [{**whole, "block_index": 0}]
    anchor = {"name": facts["name"]}
    partitions, current = [], anchor
    for field in FIELDS[1:]:
        value = facts[field]
        candidate = {**current, field: value}
        if fits(block(candidate)):
            current = candidate
            continue
        if current != anchor:
            partitions.append(block(current))
        current = {**anchor, field: value}
        if fits(block(current)):
            continue
        if field == "description" and value:
            chunks, join = value.split(), " ".join
        elif field == "weight_detail" and value:
            chunks, join = value, list
        else:
            raise ValueError(
                f"Atomic field {field} does not fit for position {card['menu_item_id']}"
            )
        pending = []
        for chunk in chunks:
            if fits(block({**anchor, field: join([*pending, chunk])})):
                pending.append(chunk)
                continue
            if not pending or not fits(block({**anchor, field: join([chunk])})):
                raise ValueError(
                    f"Atomic part of {field} does not fit for position {card['menu_item_id']}"
                )
            partitions.append(block({**anchor, field: join(pending)}))
            pending = [chunk]
        current = {**anchor, field: join(pending)}
    partitions.append(block(current))
    return [{**row, "block_index": index} for index, row in enumerate(partitions)]
