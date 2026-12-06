"""Explicit optional encoder run; never invoked by the lightweight notebooks"""

import argparse
from pathlib import Path

from . import ROOT
from .blocks import pair_blocks
from .encoding import ModelAdapter, environment_info
from .io import queries_from_scenarios, read_jsonl, write_new_json
from .schema import cards_from_tables

BATCH_SIZE = 8


def aggregate_blocks(vectors, blocks, position_ids):
    import numpy as np

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(blocks) or not np.isfinite(vectors).all():
        raise ValueError("Invalid block vector matrix")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Zero block vector")
    vectors = vectors / norms
    if set(position_ids) != {b["menu_item_id"] for b in blocks} or len(set(position_ids)) != len(
        position_ids
    ):
        raise ValueError("Position coverage differs from canonical cards")
    grouped = {key: [] for key in position_ids}
    for row, vector in zip(blocks, vectors):
        grouped[row["menu_item_id"]].append(vector)
    result = np.stack([np.mean(grouped[key], axis=0) for key in position_ids])
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Block mean is a zero vector")
    return result / norms


def encode(model, output, *, allow_reviewed_code=False):
    import numpy as np

    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new output directory for newly encoded vectors")
    adapter = ModelAdapter(
        model,
        device="cpu",
        dtype="float32",
        threads=4,
        allow_reviewed_code=allow_reviewed_code,
    )
    adapter.load()
    cards = cards_from_tables(ROOT / "data/corpus")
    blocks = [block for card in cards for block in pair_blocks(card, adapter.tokenizer, adapter.spec)]
    output.mkdir(parents=True)
    for mode in ("a", "b"):
        order = sorted(range(len(blocks)), key=lambda i: blocks[i][f"tokens_{mode}"])
        vectors = np.empty((len(blocks), adapter.spec["embedding_dimension"]), dtype=np.float32)
        for start in range(0, len(order), 64):
            indices = order[start : start + 64]
            vectors[indices] = adapter.encode(
                [blocks[i][f"text_{mode}"] for i in indices], batch_size=BATCH_SIZE
            )
        np.save(
            output / f"{mode}.npy",
            aggregate_blocks(vectors, blocks, [c["menu_item_id"] for c in cards]),
            allow_pickle=False,
        )
    query_ids = {}
    for split in ("tuning", "test"):
        scenarios = read_jsonl(ROOT / f"data/experiment/{split}_scenarios.jsonl")
        queries = queries_from_scenarios(scenarios)
        values = adapter.encode(
            [q["text"] for q in queries], kind="query", batch_size=BATCH_SIZE
        )
        np.save(output / f"{split}_queries.npy", values, allow_pickle=False)
        query_ids[split] = [q["query_id"] for q in queries]
    write_new_json(
        output / "encoding.json",
        {
            "model": model,
            "commit": adapter.spec["commit_sha"],
            "environment": environment_info(),
            "query_ids": query_ids,
            "card_ids": [c["menu_item_id"] for c in cards],
            "fact_blocks": len(blocks),
            "note": "New encoding run; float32 near-ties may differ from the frozen article rankings.",
        },
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("minilm", "e5_base", "giga", "qwen"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-reviewed-code", action="store_true")
    args = parser.parse_args()
    encode(args.model, args.output, allow_reviewed_code=args.allow_reviewed_code)


if __name__ == "__main__":
    main()
