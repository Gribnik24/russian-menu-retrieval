"""Run deterministic synthesis with explicit input and output locations"""

from __future__ import annotations

import json
import random
import sys

from .common import dump_json, write_csv
from .constants import FILES, HEADERS, N_DISHES, N_ITEMS, SEED, STAMP
from .recipes import (
    apply_authored_descriptions,
    apply_corpus_corrections,
    apply_final_names,
    choose_recipes,
)
from .sources import read_original
from .tables import build_tables
from .validation import validate


def main(*, paths):
    rng = random.Random(SEED)
    original, profile = read_original(paths=paths)
    print("Original export decoded and validated", flush=True)
    recipes = choose_recipes(profile, original, rng, paths=paths)
    corrections = json.loads((paths.output / "corpus_corrections.json").read_text(encoding="utf-8"))
    if corrections.get("schema_version") != 2:
        raise ValueError("Expected the recipe and portion settings for the article menu")
    tables, provenance, features = build_tables(recipes, profile, rng, corrections)
    apply_final_names(tables["dishes"])
    corpus_revision = apply_corpus_corrections(tables, features, provenance, recipes, corrections)
    description_revision = apply_authored_descriptions(tables, features, paths=paths)
    validation = validate(tables, original, provenance, features)
    for table in ("categories", "dishes", "menu_items"):
        write_csv(table + ".csv", tables[table], HEADERS[table], paths=paths)
    write_csv("provenance.csv", provenance, paths=paths)
    write_csv("research_features.csv", features, paths=paths)
    dump_json(paths.output / "original_profile.json", profile)
    manifest = {
        "seed": SEED,
        "python_version": sys.version.split()[0],
        "synthetic_snapshot_utc": STAMP.isoformat(),
        "target_menu_items": N_ITEMS,
        "target_dishes": N_DISHES,
        "encoding_csv": "utf-8-sig",
        "encoding_json": "utf-8",
        "null_csv": "NULL",
        "currency": "RUB",
        "quantity_units": ["г.", "мл"],
        "recipe_sources": FILES,
        "validation": validation,
        "corpus_revision": corpus_revision,
        "description_revision": description_revision,
    }
    dump_json(paths.output / "manifest.json", manifest)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)
