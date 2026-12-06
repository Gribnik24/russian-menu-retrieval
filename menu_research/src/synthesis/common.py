"""Text, JSON and CSV helpers"""

from __future__ import annotations

import csv
import json
import re


def norm(value):
    return re.sub("[^а-яa-z0-9]+", " ", str(value).lower().replace("ё", "е")).strip()


def ingredient_key(value):
    return " ".join(sorted((word[:5] for word in norm(value).split())))


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(name, rows, fields=None, *, paths):
    fields = fields or list(rows[0])
    with (paths.output / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "NULL" if value is None else value for key, value in row.items()})


def words(value):
    return norm(value).split()
